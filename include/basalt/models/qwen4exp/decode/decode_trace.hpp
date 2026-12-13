// include/basalt/models/qwen4exp/decode/decode_trace.hpp - the decode loop's timing records: the GPU's idle gaps
// between verify windows and draft rounds (--profile) and the stream events at the loop's graph launches
// (--exp host_ev=1).
#pragma once

#include "basalt/core/decode_host_timing.hpp"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <string>
#include <vector>

namespace basalt::core {

/// --profile: the GPU's idle time between a verify window and the draft round after it, and back (from globaltimer
/// stamps of the window's first and last kernels and the drafter's), summed for profile_report.
struct DecodeGaps {
    unsigned long long verify_end = 0, draft_end = 0, verify_prev_end = 0;
    double v2d = 0, d2v = 0, draft_gpu = 0;
    long long n_v2d = 0, n_d2v = 0;
    // host time between marks on the decode loop's path (mark(i) adds the time since the last mark to hms[i])
    bool host_on = false;
    double hms[32] = {};
    std::chrono::steady_clock::time_point hlast{};
    void mark(int i) {
        DecodeHostTiming::mark(i);
        if (!host_on) return;
        const auto n = std::chrono::steady_clock::now();
        if (i >= 0) hms[i] += std::chrono::duration<double, std::milli>(n - hlast).count();
        hlast = n;
    }
};
DecodeGaps& decode_gaps();

/// --exp host_ev=1: stream events at the decode loop's graph launches (verify, commit, draft), resolved into GPU-side
/// spans and idle gaps per window at the end of a request.
struct DecodeEvents {
    enum Kind { kVerifyPre, kVerifyPost, kCommitPre, kCommitPost, kDraftPre, kDraftPost, kRunEntry, kKinds };
    bool on = false;
    std::vector<cudaEvent_t> ev;     // [window * kKinds + kind]
    std::vector<char> set;
    size_t window = 0;
    cudaEvent_t cal = nullptr;       // clock alignment: the host time of GPU time zero (ms)
    double cal_host = 0;
    std::vector<unsigned> tags;      // per window: what the host did around it (bit per kind of work)
    void tag(unsigned bits) { if (on && window < tags.size()) tags[window] |= bits; }
    std::vector<std::array<double, 10>> hs;   // per window: host times (ms) of the loop's stations
    void stamp(int i) {
        if (!on || window >= hs.size()) return;
        hs[window][(size_t) i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void enable(size_t max_windows);
    void next_window() { if (on) ++window; }
    void record(Kind k, cudaStream_t s, size_t ahead = 0);
    /// per-window medians and means (ms) of the spans and gaps; clears the trace
    std::string report();
};
DecodeEvents& decode_events();

}  // namespace basalt::core
