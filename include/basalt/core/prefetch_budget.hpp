// include/basalt/core/prefetch_budget.hpp - compute-shadow-bounded speculative prefetch controller.
//
// Speculative lookahead prefetching of MoE expert slabs only wins when extra speculative reads fit inside the
// compute shadow of the current layer (t_comp) or exceed the breakeven predictor accuracy:
//
//     k_budget = floor((t_comp * B_eff) / slab_bytes)
//     h*       = max(0, 1 - (t_comp * B_eff) / (k_spec * slab_bytes))
//
// Clamping speculative issue width to k_budget guarantees h* = 0 (strict non-regression regardless of hit rate)
// while capturing any hit that lands behind the compute shadow. Self-calibrates via EMA over measured layer
// compute times and effective read bandwidth.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace basalt::core {

/// Maximum speculative slabs that fit cleanly within one layer's compute shadow and available queue headroom.
inline int compute_prefetch_budget(double compute_us, double effective_bw_bps, uint64_t slab_bytes, int max_misses,
                                   int idle_slots, double min_confidence = 0.0, double predicted_confidence = 1.0) {
    if (!std::isfinite(compute_us) || !std::isfinite(effective_bw_bps) || !std::isfinite(min_confidence) ||
        !std::isfinite(predicted_confidence)) {
        return 0;
    }
    if (compute_us <= 0.0 || effective_bw_bps <= 0.0 || slab_bytes == 0 || max_misses <= 0 || idle_slots <= 0) {
        return 0;
    }
    if (predicted_confidence < min_confidence) return 0;

    const double shadow_bytes = (compute_us * 1e-6) * effective_bw_bps;
    const double raw = std::floor(shadow_bytes / static_cast<double>(slab_bytes));
    const int cap = std::min(max_misses, idle_slots);
    if (raw <= 0.0) return 0;
    if (raw >= static_cast<double>(cap)) return cap;
    return static_cast<int>(raw);
}

/// Breakeven predictor hit rate h* in [0, 1] required for `k_spec` speculative slabs not to regress throughput.
/// Returns 0.0 when `k_spec` fits completely inside the compute shadow (`k_spec <= k_budget`).
inline double prefetch_breakeven_hit_rate(int k_spec, double compute_us, double effective_bw_bps,
                                          uint64_t slab_bytes) {
    if (k_spec <= 0 || slab_bytes == 0 || !std::isfinite(compute_us) || !std::isfinite(effective_bw_bps) ||
        effective_bw_bps <= 0.0) {
        return 1.0;
    }
    if (compute_us <= 0.0) return 1.0;
    const double shadow_bytes = (compute_us * 1e-6) * effective_bw_bps;
    const double spec_bytes = static_cast<double>(k_spec) * static_cast<double>(slab_bytes);
    const double h = 1.0 - (shadow_bytes / spec_bytes);
    return std::clamp(h, 0.0, 1.0);
}

/// Self-calibrating EMA tracker for per-layer compute shadow and effective storage bandwidth.
class PrefetchBudgetTracker {
public:
    static constexpr double kAlpha = 0.20;

    void reset() {
        compute_us_ = 0.0;
        bw_bps_ = 0.0;
        compute_samples_ = 0;
        bw_samples_ = 0;
    }

    void observe_compute_us(double us) {
        if (!std::isfinite(us) || us <= 0.0) return;
        compute_us_ = compute_samples_ == 0 ? us : (1.0 - kAlpha) * compute_us_ + kAlpha * us;
        ++compute_samples_;
    }

    void observe_bw_bps(double bw_bps) {
        if (!std::isfinite(bw_bps) || bw_bps <= 0.0) return;
        bw_bps_ = bw_samples_ == 0 ? bw_bps : (1.0 - kAlpha) * bw_bps_ + kAlpha * bw_bps;
        ++bw_samples_;
    }

    double compute_us() const { return compute_us_; }
    double bw_bps() const { return bw_bps_; }
    uint64_t compute_samples() const { return compute_samples_; }

    int budget(double live_bw_bps, uint64_t slab_bytes, int max_misses, int idle_slots, double min_confidence = 0.0,
               double predicted_confidence = 1.0) const {
        const double bw = (std::isfinite(live_bw_bps) && live_bw_bps > 0.0) ? live_bw_bps : bw_bps_;
        return compute_prefetch_budget(compute_us_, bw, slab_bytes, max_misses, idle_slots, min_confidence,
                                       predicted_confidence);
    }

private:
    double compute_us_ = 0.0;
    double bw_bps_ = 0.0;
    uint64_t compute_samples_ = 0;
    uint64_t bw_samples_ = 0;
};

}  // namespace basalt::core
