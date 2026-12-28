// include/basalt/core/lab_clock.hpp - lab: LAB_CLOCK=N prints every N decode windows where the host's time went, in ms a window; LAB_WLOG=file: a line for every window of a lone chat (Session::decode_window).
#pragma once

#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"

#include <cstdio>
#include <cstdlib>

namespace basalt::lab {

inline long windows_begun = 0;   // decode windows since the start (Session::step_impl)

/// LAB_SENS=S:KEEP: how much does each group of S layers matter? In every window another group (the last turn: none) keeps only the KEEP heaviest experts of a token. LAB_SENS_LOG=file: position, rows and turn of every window.
struct Sens {
    int size = 0, keep = 1;
    static const Sens& get() {
        static const Sens s = [] {
            Sens o;
            if (const char* v = std::getenv("LAB_SENS")) std::sscanf(v, "%d:%d", &o.size, &o.keep);
            return o;
        }();
        return s;
    }
};

/// LAB_ALT=N: every N tokens of a reply the other of two ways (A, B) is at work, so that both meet the same moods of the drive; ms a token of each are counted (Session::decode_window). A switch that knows it: LAB_PIPE=1 is on in B alone.
struct Alt {
    long every = 0, windows = 0, tokens[2] = {};
    double ms[2] = {};
    int now = 0;   // 0: A, 1: B
    long long last_pos = -1;
    std::chrono::steady_clock::time_point last{};
    static Alt& get() {
        static Alt a = [] {
            Alt o;
            if (const char* v = std::getenv("LAB_ALT")) o.every = std::atol(v);
            return o;
        }();
        return a;
    }
    /// A window begins at `pos`, `from` is where the reply did.
    void window(long long pos, long long from) {
        if (every <= 0) return;
        const auto t = std::chrono::steady_clock::now();
        if (last_pos >= 0 && pos > last_pos && pos - last_pos <= 32) {
            ms[now] += std::chrono::duration<double, std::milli>(t - last).count(), tokens[now] += (long) (pos - last_pos);
            if (++windows % 200 == 0)
                basalt::log::info("basalt", "lab alt: A %.2f ms a token (%ld), B %.2f (%ld)", ms[0] / (tokens[0] > 0 ? tokens[0] : 1), tokens[0], ms[1] / (tokens[1] > 0 ? tokens[1] : 1), tokens[1]);
        }
        last_pos = pos, last = t;
        now = (int) ((pos - from) / every & 1);
    }
};

enum Part { kIds, kLaunch, kCpu, kReadWait, kReadCpu, kRest, kParts };

struct Clock {
    using C = std::chrono::steady_clock;
    const int every = [] { const char* v = std::getenv("LAB_CLOCK"); return v ? std::atoi(v) : 0; }();
    std::FILE* const wlog = [] { const char* v = std::getenv("LAB_WLOG"); return v != nullptr && *v != 0 ? std::fopen(v, "w") : nullptr; }();
    double part[kParts] = {};                        // the parts and counts of the lab's log, never cleared
    long n_reads_ = 0, n_cpu_ = 0, planned = 0;
    long quick = 0;   // LAB_AUTO: windows under the quick rules
    double ms[kParts] = {}, layer_reads[4] = {};
    long windows = 0, reads = 0, rows = 0, cpu_layers = 0, now_ = 0, late = 0;   // now_, late: the processor's experts in time and a layer late (LAB_LATE_RAM)
    C::time_point began = C::now(), first;           // first: when the window's first layer began
    double before = 0, after = 0;                    // ms from the window's start to there, and from its last layer to the picks (LAB_WLOG)
    static Clock& get() { thread_local Clock c; return c; }   // (LAB_PIPE: each half of a token has its own)
    /// Adds the time since `t` to a part and sets `t` to now.
    void lap(Part p, C::time_point& t) {
        if (!every && !wlog) return;
        const auto now = C::now();
        const double d = std::chrono::duration<double, std::milli>(now - t).count();
        ms[p] += d, part[p] += d;
        t = now;
    }
    void window(int n_rows) {   // the first layer of a window
        if (wlog) first = C::now();
        if (!every) return;
        if (windows == every) {
            const auto now = C::now();
            const double n = (double) windows, all = std::chrono::duration<double, std::milli>(now - began).count();
            double sum = 0;
            for (double x : ms) sum += x;
            basalt::log::info("basalt", "lab clock: %.1f ms a window of %.2f rows: ids %.1f, launch %.1f, processor %.1f, drive %.1f, its experts %.1f, rest %.1f, outside %.1f | %.1f experts read in %.1f+%.1f+%.1f layers (1, 2, more), processor in %.1f, its experts %.1f and %.1f late",
                         all / n, rows / n, ms[kIds] / n, ms[kLaunch] / n, ms[kCpu] / n, ms[kReadWait] / n, ms[kReadCpu] / n, ms[kRest] / n, (all - sum) / n,
                         reads / n, layer_reads[1] / n, layer_reads[2] / n, layer_reads[3] / n, cpu_layers / n, now_ / n, late / n);
            for (double& x : ms) x = 0;
            for (double& x : layer_reads) x = 0;
            windows = reads = rows = cpu_layers = now_ = late = 0;
            began = now;
        }
        ++windows;
        rows += n_rows;
    }
    void layer(int n_reads, bool cpu) {
        n_reads_ += n_reads, n_cpu_ += cpu;
        if (!every) return;
        reads += n_reads;
        layer_reads[n_reads > 2 ? 3 : n_reads] += 1;
        cpu_layers += cpu;
    }
};

/// Where a prompt's time goes on the host, summed over its layers; said and cleared by the "lab prompt" line.
struct PromptClock {
    using C = std::chrono::steady_clock;
    double ids = 0, stage = 0, read = 0, mb = 0;   // ms waiting for a layer's routing (its attention, and all before it), for a stage's copies, for the drive
    long blobs = 0, groups = 0, used = 0, layers = 0, ahead = 0, ahead_used = 0, up = 0, up_used = 0;   // up: LAB_EARLY_UP
    double plan = 0, join = 0, cpu_in = 0, cpu_run = 0;   // the host's planning of a layer; its wait for the processor's share; the share's inputs on their way, its computing
    long cpu_experts = 0, cpu_rows = 0;
    static PromptClock& get() { static PromptClock c; return c; }
    static void lap(double& to, C::time_point& t) {
        const auto now = C::now();
        to += std::chrono::duration<double, std::milli>(now - t).count();
        t = now;
    }
};

}  // namespace basalt::lab
