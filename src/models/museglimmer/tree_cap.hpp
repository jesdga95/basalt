// src/models/museglimmer/tree_cap.hpp - draft-tree node caps and passive auto adjustment.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace basalt::models::museglimmer {

constexpr int kTreeCapAuto = 0;
constexpr int kTreeCapMin = 16;
constexpr int kTreeCapMax = 64;
constexpr int kTreeCap16 = 16;
constexpr int kTreeCap32 = 32;
constexpr int kTreeCap64 = 64;

inline bool tree_cap_valid_requested(int cap) {
    return cap == kTreeCapAuto || (cap >= kTreeCapMin && cap <= kTreeCapMax);
}

inline int tree_cap_clamp(int cap) { return std::clamp(cap, kTreeCapMin, kTreeCapMax); }
inline int tree_cap_resolve(int requested) { return requested == kTreeCapAuto ? 32 : requested; }

inline int tree_cap_offered(int cap_nodes, int max_n, int pending) {
    if (cap_nodes <= 0 || max_n < 0 || pending < 0) return 0;
    return std::max(0, std::min({cap_nodes, max_n + 1, pending + 1}) - 1);
}

struct TreeCapObservation {
    int cap = 0;
    int accepted_draft = 0;
    int offered = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
};

inline int tree_cap_tokens_advanced(const TreeCapObservation& o) {
    if (o.accepted_draft < 0 || o.offered < o.accepted_draft || o.draft_ms < 0.0 || o.verify_ms < 0.0 ||
        !std::isfinite(o.draft_ms) || !std::isfinite(o.verify_ms))
        return -1;
    return o.accepted_draft + 1;
}

inline double tree_cap_rate(const TreeCapObservation& o) {
    const int advanced = tree_cap_tokens_advanced(o);
    const double wall = o.draft_ms + o.verify_ms;
    if (advanced < 0 || wall <= 0.0) return -1.0;
    return (double) advanced / wall * 1000.0;
}

inline double tree_cap_acceptance(const TreeCapObservation& o) {
    if (o.offered <= 0 || o.accepted_draft < 0 || o.accepted_draft > o.offered) return 0.0;
    return (double) o.accepted_draft / (double) o.offered;
}

struct TreeCapEvent {
    int old_cap = 0;
    int new_cap = 0;
    double prior_rate = 0.0;
    double observed_rate = 0.0;
    double delta_pct = 0.0;
    int windows = 0;
};

/// Compares consecutive blocks of ordinary decode windows. Every block advances the real
/// conversation; there are no candidate-only or benchmark windows.
///
/// A block spans 32 ordinary windows, not 8: eight windows (~34 tokens) showed
/// block-to-block swings of tens of percent, so the cap changed about once per
/// eight windows and paid a draft-graph drop/recapture for noise. Thirty-two
/// windows (~135 tokens) average that noise out and bound a cap change to at
/// most one per 32 windows, while the comparison, deadband and step rules
/// below are unchanged, so adaptation still uses only ordinary decode data.
struct TreeCapController {
    static constexpr int kWindowSamples = 32;
    static constexpr int kInitialStep = 4;
    static constexpr double kDeadband = 0.03;
    static constexpr double kWorkloadShift = 0.20;

    int current_cap() const { return cap_; }
    void reset() { *this = TreeCapController{}; }

    std::vector<TreeCapEvent> take_events() {
        std::vector<TreeCapEvent> out;
        out.swap(events_);
        return out;
    }

    int observe(const TreeCapObservation& o) {
        if (o.cap != cap_ || tree_cap_rate(o) < 0.0) return cap_;
        const double wall = o.draft_ms + o.verify_ms;
        advanced_ += tree_cap_tokens_advanced(o);
        if (o.offered > 0) {
            accepted_ += o.accepted_draft;
            offered_ += o.offered;
        }
        wall_ms_ += wall;
        ++samples_;
        if (samples_ < kWindowSamples) return cap_;

        const double acceptance = offered_ > 0 ? (double) accepted_ / (double) offered_ : 0.0;
        const double rate = wall_ms_ > 0.0 ? (double) advanced_ / wall_ms_ * 1000.0 : 0.0;
        if (rate <= 0.0) {
            clear_block();
            return cap_;
        }

        if (!has_baseline_) {
            baseline_rate_ = rate;
            baseline_acceptance_ = acceptance;
            has_baseline_ = true;
            direction_ = -1;
            step_ = kInitialStep;
        } else if (std::abs(acceptance - baseline_acceptance_) >= kWorkloadShift) {
            // Rebaseline on a sharp acceptance shift. This does not identify text or cause.
            baseline_rate_ = rate;
            baseline_acceptance_ = acceptance;
            direction_ = -1;
            step_ = kInitialStep;
            prior_rate_ = rate;
            has_comparison_ = true;
            clear_block();
            return cap_;
        } else {
            const double delta = rate / baseline_rate_ - 1.0;
            if (delta < -kDeadband) {
                direction_ = -direction_;
                step_ = std::max(1, step_ / 2);
            } else if (delta > kDeadband) {
                // The current direction improved measured throughput; keep following it.
            } else if ((cap_ == kTreeCapMin && direction_ < 0) || (cap_ == kTreeCapMax && direction_ > 0)) {
                // Within the noise band at the boundary in the direction of travel, do not oscillate.
                baseline_rate_ = rate;
                baseline_acceptance_ = acceptance;
                prior_rate_ = rate;
                has_comparison_ = true;
                clear_block();
                return cap_;
            } else {
                // Within the noise band, keep the direction and refine the step.
                step_ = std::max(1, step_ / 2);
            }
            baseline_rate_ = rate;
            baseline_acceptance_ = acceptance;
        }

        const int next = tree_cap_clamp(cap_ + direction_ * step_);
        if (next != cap_) {
            const double delta_pct = has_comparison_ ? (rate / prior_rate_ - 1.0) * 100.0 : 0.0;
            events_.push_back(TreeCapEvent{cap_, next, has_comparison_ ? prior_rate_ : rate, rate,
                                           delta_pct, samples_});
            cap_ = next;
        } else {
            // Reverse at the boundary so continued conversation data can search back inward.
            direction_ = -direction_;
            step_ = 1;
        }
        prior_rate_ = rate;
        has_comparison_ = true;
        clear_block();
        return cap_;
    }

private:
    int cap_ = 32;
    int direction_ = -1;
    int step_ = kInitialStep;
    int accepted_ = 0;
    int offered_ = 0;
    int advanced_ = 0;
    int samples_ = 0;
    double wall_ms_ = 0.0;
    double baseline_rate_ = 0.0;
    double baseline_acceptance_ = 0.0;
    double prior_rate_ = 0.0;
    bool has_baseline_ = false;
    bool has_comparison_ = false;
    std::vector<TreeCapEvent> events_;

    void clear_block() {
        accepted_ = offered_ = advanced_ = samples_ = 0;
        wall_ms_ = 0.0;
    }
};

}  // namespace basalt::models::museglimmer
