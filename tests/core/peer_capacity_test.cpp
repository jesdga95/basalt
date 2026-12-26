// A tier takes the widest window a model's batch windows hold: the rows of a full batch window times the experts a row uses (peer_experts.hpp).
#include "basalt/core/peer_experts.hpp"

#include <cstdint>
#include <cstdio>

int main() {
    using basalt::core::PeerExperts;
    constexpr int64_t rows = 128, used = 10, want = rows * used;
    PeerExperts::set_capacity(want);
    if (PeerExperts::capacity() != want) {
        std::printf("peer_capacity_test: asked for %lld entries, the tier takes %lld\n", (long long) want, (long long) PeerExperts::capacity());
        return 1;
    }
    PeerExperts::set_capacity(64);   // a later, narrower ask never lowers it
    if (PeerExperts::capacity() != want) {
        std::printf("peer_capacity_test: a narrower ask lowered the capacity to %lld\n", (long long) PeerExperts::capacity());
        return 1;
    }
    std::printf("peer_capacity_test: %lld entries\n", (long long) want);
    return 0;
}
