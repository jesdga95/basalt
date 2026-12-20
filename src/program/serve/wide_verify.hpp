// src/program/serve/wide_verify.hpp - per-request limits on long history proposals.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::program::serve {

class WideVerify {
public:
    static constexpr int kRows = 32;

    int rows(int64_t completed, bool low_ram) const {
        return low_ram || completed < retry_at_ ? kRows / 2 : kRows;
    }

    // Price only full windows. A slow one with experts in host memory gives
    // the next few windows a smaller working set before trying full width
    // again. Bound the influence of a single stall on the moving average.
    void observe(int64_t completed, double ms, bool host_experts) {
        if (!(ms > 0)) return;
        if (usual_ms_ == 0) usual_ms_ = ms;
        const double slow = 1.5 * usual_ms_;
        if (host_experts && ms > slow) retry_at_ = completed + 4;
        usual_ms_ += (std::min(ms, slow) - usual_ms_) / 8;
    }

private:
    double usual_ms_ = 0;
    int64_t retry_at_ = 0;
};

}  // namespace basalt::program::serve
