#pragma once

#include "basalt/model/flag_defaults.hpp"
#include <cstdint>
#include <vector>

namespace basalt::core {
// Set once, before the loader starts. Only the isolated server probe may search up to OOM.
struct PinCalibration {
    bool measuring = false;
    bool bulk_start = true;
    uint64_t refine_layer = UINT64_MAX;
    uint64_t refine_start_bytes = 0;
    bool calibrated = false;
    uint64_t peak = 0;
    static constexpr uint64_t default_reserve = uint64_t(model::flag_default::pin_ram_reserve_mib) << 20;
    static constexpr uint64_t minimum_headroom = 1280ull << 20;
    uint64_t reserve = default_reserve;
    constexpr uint64_t ceiling() const { return peak > reserve ? peak - reserve : 0; }

    // A zero granularity means host VMM is unavailable. Otherwise round the allowance
    // down so the driver's rounding up of the allocation cannot exceed it.
    static constexpr bool fits(uint64_t bytes, uint64_t remaining, uint64_t granularity) {
        return granularity != 0 && bytes <= remaining - remaining % granularity;
    }

    // The unused part of the ceiling is extra headroom.
    uint64_t headroom(const std::vector<uint64_t>& spans, uint64_t granularity) const {
        uint64_t remaining = ceiling();
        for (uint64_t bytes : spans) {
            if (!fits(bytes, remaining, granularity)) break;
            const uint64_t padding = bytes % granularity ? granularity - bytes % granularity : 0;
            remaining -= bytes + padding;
        }
        return peak - (ceiling() - remaining);
    }

    bool enforce_minimum(const std::vector<uint64_t>& spans, uint64_t granularity) {
        if (!calibrated || !granularity || reserve >= minimum_headroom ||
            headroom(spans, granularity) > minimum_headroom) return false;
        reserve = minimum_headroom;
        return true;
    }
};
inline PinCalibration pin_calibration;
}  // namespace basalt::core
