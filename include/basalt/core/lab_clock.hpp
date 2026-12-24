// include/basalt/core/lab_clock.hpp - lab: LAB_CLOCK=N prints every N decode windows where the host's time went, in ms a window.
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace basalt::lab {

enum Part { kIds, kLaunch, kCpu, kReadWait, kReadCpu, kRest, kParts };

struct Clock {
    using C = std::chrono::steady_clock;
    const int every = [] { const char* v = std::getenv("LAB_CLOCK"); return v ? std::atoi(v) : 0; }();
    double ms[kParts] = {}, layer_reads[4] = {};
    long windows = 0, reads = 0, rows = 0, cpu_layers = 0;
    C::time_point began = C::now();
    static Clock& get() { static Clock c; return c; }
    /// Adds the time since `t` to a part and sets `t` to now.
    void lap(Part p, C::time_point& t) {
        if (!every) return;
        const auto now = C::now();
        ms[p] += std::chrono::duration<double, std::milli>(now - t).count();
        t = now;
    }
    void window(int n_rows) {   // the first layer of a window
        if (!every) return;
        if (windows == every) {
            const auto now = C::now();
            const double n = (double) windows, all = std::chrono::duration<double, std::milli>(now - began).count();
            double sum = 0;
            for (double x : ms) sum += x;
            std::fprintf(stderr, "lab clock: %.1f ms a window of %.2f rows: ids %.1f, launch %.1f, processor %.1f, drive %.1f, its experts %.1f, rest %.1f, outside %.1f | %.1f experts read in %.1f+%.1f+%.1f layers (1, 2, more), processor in %.1f\n",
                         all / n, rows / n, ms[kIds] / n, ms[kLaunch] / n, ms[kCpu] / n, ms[kReadWait] / n, ms[kReadCpu] / n, ms[kRest] / n, (all - sum) / n,
                         reads / n, layer_reads[1] / n, layer_reads[2] / n, layer_reads[3] / n, cpu_layers / n);
            for (double& x : ms) x = 0;
            for (double& x : layer_reads) x = 0;
            windows = reads = rows = cpu_layers = 0;
            began = now;
        }
        ++windows;
        rows += n_rows;
    }
    void layer(int n_reads, bool cpu) {
        if (!every) return;
        reads += n_reads;
        layer_reads[n_reads > 2 ? 3 : n_reads] += 1;
        cpu_layers += cpu;
    }
};

}  // namespace basalt::lab
