#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace basalt::core {

class PolicyGuard {
public:
    void set_enabled(bool enabled) {
        enabled_ = enabled;
        reset();
        fallbacks_ = 0;
    }

    void reset() {
        active_ = true;
        strikes_ = 0;
        count_ = 0;
        seen_ = 0;
    }

    bool observe(uint64_t window_ns, uint32_t tokens, uint64_t policy_ns, uint64_t reads) {
        if (!enabled_ || !active_ || tokens == 0 || window_ns == 0) return active_;
        const double cost = (double) window_ns / tokens;
        const double read_rate = (double) reads / tokens;
        const double overhead = (double) policy_ns / window_ns;
        if (count_ >= 2) {
            const double baseline = median(costs_, count_);
            const double baseline_reads = median(reads_, count_);
            const bool slow = cost > baseline * 1.25;
            const bool explained = overhead > 0.01 || (baseline_reads > 0 && read_rate > baseline_reads * 1.25);
            strikes_ = slow && explained ? strikes_ + 1 : 0;
            if (strikes_ >= 2) {
                active_ = false;
                ++fallbacks_;
            }
        }
        costs_[seen_ % costs_.size()] = cost;
        reads_[seen_ % reads_.size()] = read_rate;
        ++seen_;
        count_ = std::min(count_ + 1, costs_.size());
        return active_;
    }

    bool active() const { return active_; }
    unsigned fallbacks() const { return fallbacks_; }

private:
    template <size_t N>
    static double median(const std::array<double, N>& values, size_t count) {
        count = std::min(count, N);
        if (count == 0) return 0;
        std::array<double, N> sorted = values;
        for (size_t i = 1; i < count; ++i)
            for (size_t j = i; j > 0 && sorted[j] < sorted[j - 1]; --j) std::swap(sorted[j], sorted[j - 1]);
        return sorted[count / 2];
    }

    bool enabled_ = false, active_ = true;
    unsigned strikes_ = 0, fallbacks_ = 0;
    size_t count_ = 0, seen_ = 0;
    std::array<double, 4> costs_{}, reads_{};
};

}  // namespace basalt::core
