// src/program/serve/prompt_window.hpp - scheduling batch windows between synchronized prompt chunks.
#pragma once

#include <algorithm>
#include <chrono>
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
            first = first || (newly_admitted[b] && s.active && s.produced < std::min<int64_t>(s.max_new, 16));
        }
        if (!first || !ready()) return true;
        if (!next()) return false;
    }
    return true;
}

/// Apply leading stops for active slots. A line that is exactly "TRACE" is passed over and stays in the queue:
/// dispatch takes it later, and its trace_reply is a no-op once a window's gaps_flush answered it. Any other
/// command keeps its place before the next window.
template <class Slot>
bool prompt_window_queue(std::deque<std::string>& lines, std::vector<Slot>& slots) {
    for (size_t i = 0; i < lines.size();) {
        const std::string& cmd = lines[i];
        if (cmd == "TRACE") { ++i; continue; }   // passed over, not popped: the walk continues past it
        if (cmd.rfind("BSTOP ", 0) != 0) return false;
        const int b = std::atoi(cmd.c_str() + 6);
        if (b < 0 || b >= (int) slots.size() || !slots[(size_t) b].active) return false;
        slots[(size_t) b].stop = true;
        lines.erase(lines.begin() + (long) i);
    }
    for (const Slot& s : slots)
        if (s.active) return true;
    return false;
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

}  // namespace basalt::program::serve
