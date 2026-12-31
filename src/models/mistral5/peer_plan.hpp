#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace basalt::models::mistral5::asym {

// Each candidate ends on a complete projection tile. Zero leaves the whole operation on the primary.
constexpr int cuts = 6;
constexpr int cut(int index) { return 2048 + 512 * index; }
constexpr int input = 3072, stride = input / 128 * 132, up_bytes = input * stride;
// The same buffer also returns a dense partial, even at the two smallest projection sizes.
constexpr int output_width(int suffix) { return std::max(suffix, input); }
constexpr size_t helper_bytes(int suffix) {
    // Includes room for the staging buffers, runtime modules and subsequent session allocation.
    return (size_t(672) << 20) + 8 * up_bytes + size_t(32) * stride * suffix;
}
constexpr int fit(size_t free_bytes) {
    for (int i = cuts - 1; i >= 0; --i)
        if (free_bytes >= helper_bytes(cut(i))) return cut(i);
    return 0;
}

constexpr int capacity(int reserve_mib, size_t free_bytes) {
    return reserve_mib <= 0 ? 0 : fit(std::min(free_bytes, size_t(reserve_mib) << 20));
}

using Samples = std::array<float, 3>;
inline float median(Samples times) {
    for (float x : times)
        if (!(x > 0) || !std::isfinite(x)) return 0;
    std::sort(times.begin(), times.end());
    return times[1];
}

inline bool use_helper(float local, float split) {
    return local > 0 && std::isfinite(local) && split > 0 && split < local * 0.97f;
}

struct Profile {
    float local = 0;
    std::array<float, cuts> split{};

    int choose(bool routed) const {
        float best = local;
        for (auto t : split)
            if (t > 0 && t < best) best = t;
        // Routed blocks share the peer with experts. Among near ties, prefer the smaller suffix.
        const float limit = routed ? 1.03f * best : best;
        for (int i = 0; i < cuts; ++i)
            if (use_helper(local, split[i]) && split[i] <= limit) return cut(i);
        return 0;
    }
};

struct Division {
    int plain = 0, routed = 0;
    bool dense = false;
    bool active() const { return plain || routed || dense; }
};

}  // namespace basalt::models::mistral5::asym
