// include/basalt/core/diag.hpp - the engine's diagnostic switches, set from the command line before any work starts. The ones
// with a name or a path are in diag_names.hpp: this header reaches kernels' files, which stay free of <string> and <map>.
#pragma once

namespace basalt::core {

struct Diag {
    bool profile = false;      ///< --profile: per-stage GPU stamps of the verify window (turns PDL off; not for A/B)
    bool wait_stats = false;   ///< --wait-stats: the MoE tail's wait counters, one report per 200 windows
    bool decode_timing = false;   ///< --decode-timing: the per-request decode timing line
    bool gap_warnings = false;      ///< --gap-warnings[=N|all]: a warning line per decode gap over N ms (50), rate-limited; all: no per-slot limit
    double gap_warnings_bar_ms = 50;
    bool gap_warnings_all = false;
    double trace_ring_s = 0;   ///< --trace-ring SECONDS (0-60): > 0 runs the flight recorder, dumping on request
    double trace_gap_ms = 0;   ///< --trace-gap-ms MS: a decode gap of MS or more dumps the flight recorder (at most once a minute)
    bool zero_doorbell = false;   ///< --force-zero-doorbell: every window on the zero-doorbell graph (a scheduling test)
    bool cpu_dispatch = false;   ///< --diag-cpu-dispatch: at the tier's final report, the native CPU rows by
                                ///< operation, formats and token count, with the part the ggml dots ran
    bool main_card_bits = false;   ///< --diag-main-card-bits: a stage on another card computes the main card's bits (its cuBLAS algorithms, the SM count its kernels plan by): the bitwise A/B of a peer or a split against one card
};

inline Diag& diagnostics() {
    static Diag d;
    return d;
}

// The value of experiment gate `name` (--exp name=V), or `def` when it was not given.
double exp_flag(const char* name, double def = 0.0);

}  // namespace basalt::core
