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

// Settle the pending commit in the form it was launched in. A failed settle must leave the old graph selected.
template<class Settle>
bool refresh_peer_tail(const int32_t* primary, const std::vector<int32_t>& peer, std::size_t n, bool& off, Settle settle) {
    const bool next = !peer_coverage(primary, peer, n);
    if (next == off) return true;
    if (!settle()) return false;
    off = next;
    return true;
}

}  // namespace basalt::core::verify_detail
