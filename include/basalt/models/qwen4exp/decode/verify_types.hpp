// include/basalt/models/qwen4exp/decode/verify_types.hpp - the small types around a VERIFY window (verify.hpp): the
// expert hits a window plans its rows from, and the --profile and --exp host_ev=1 traces of the decode loop.
#pragma once

#include "basalt/core/decode_host_timing.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

/// The CPU pool for a window: x_f (n_tok, n_embd), ids (n_tok, k) -> out (n_tok * k, n_embd), hit rows zeroed.
using PoolMultiFn = void (*)(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                             int64_t layer);

struct VerifyHits {
    const int32_t* d_res = nullptr;      ///< device [n_layers * n_expert] slot or -1
    const int32_t* h_res = nullptr;      ///< host [n_layers * n_expert] slot or -1 (when all >= 0 in stage: zero-doorbell)
    const uint8_t* cache_base = nullptr; ///< slot 0 of the VRAM expert arena
    const uint64_t* slot_off = nullptr;   // host per-slot offsets when slots differ in size (null: slot * blob)
    int64_t n_slots = 0;   // how many (for the device copy)
    int64_t blob = 0;
    uint8_t* routing = nullptr;  ///< optional CLI trace: per layer, the window's ids followed by its weights
};

/// --profile: the GPU's idle time between a verify window and the draft round after it, and back (from globaltimer
/// stamps of the window's first and last kernels and the drafter's), summed for profile_report.
struct DecodeGaps {
    std::mutex mu;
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
        std::lock_guard<std::mutex> lk(mu);
        if (i >= 0 && hlast != std::chrono::steady_clock::time_point{})
            hms[i] += std::chrono::duration<double, std::milli>(n - hlast).count();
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

/// The routed-expert counts of every verifier's zero-doorbell windows, summed into `out` ([n] counts, n = n_layers *
/// n_expert; they only grow, wrapping at 2^32: a reader takes differences). False when no verifier keeps them. Copied
/// on a stream of its own, beside any window in flight.
bool route_tally_read(int64_t n, std::vector<uint32_t>& out);

}  // namespace basalt::core
