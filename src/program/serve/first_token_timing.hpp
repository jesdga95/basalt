#pragma once

#include <array>
#include <chrono>
#include <cstdint>

namespace basalt::program::serve {

struct FirstTokenTiming {
    using Clock = std::chrono::steady_clock;
    enum Phase { Wait, Match, Ram, Disk, Kv, Park, Restore, Adapt, Ple, Windows, Commit, Mtp, Checkpoint,
                 Batched, Refill, Other, Prep, First, Count };

    explicit FirstTokenTiming(Clock::time_point start) : last(start) {}

    void mark(Phase phase, Clock::time_point now) {
        ms[phase] += std::chrono::duration<double, std::milli>(now - last).count();
        last = now;
    }
    void log() const;

    std::array<double, Count> ms{};
    Clock::time_point last;
    int64_t prompt_windows{};
    bool emitted{};
};

}  // namespace basalt::program::serve
