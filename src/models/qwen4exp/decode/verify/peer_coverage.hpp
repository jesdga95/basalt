#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core::verify_detail {

// An expert is missing only if both slot indices are negative. Copies on a peer count once.
inline bool peer_coverage(const int32_t* primary, const std::vector<int32_t>& peer, std::size_t n) {
    if (primary == nullptr || n == 0 || peer.size() != n) return false;
    int32_t missing = 0;
    for (std::size_t i = 0; i < n; ++i) missing |= primary[i] & peer[i];
    return missing >= 0;
}

}  // namespace basalt::core::verify_detail
