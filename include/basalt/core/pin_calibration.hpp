#pragma once

#include "basalt/model/flag_defaults.hpp"
#include <cstdint>

namespace basalt::core {
// Set once, before the loader starts. Only the isolated server probe may search up to OOM.
struct PinCalibration {
    bool measuring = false;
    bool calibrated = false;
    uint64_t peak = 0;
    static constexpr uint64_t default_reserve = uint64_t(model::flag_default::pin_ram_reserve_mib) << 20;
    uint64_t reserve = default_reserve;
    constexpr uint64_t ceiling() const { return peak > reserve ? peak - reserve : 0; }
};
inline PinCalibration pin_calibration;
}  // namespace basalt::core
