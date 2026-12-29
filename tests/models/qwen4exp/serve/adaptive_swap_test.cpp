#include "models/qwen4exp/serve/adaptive_swap.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace {
using namespace basalt::models::qwen4exp::serve;

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

struct Source {
    bool resident = false, can_land = true;
    int returned = 0, released = 0;
    bool has_resident(int, int) const { return resident; }
    bool spare_land(int, int, uint64_t) { resident = can_land; return resident; }
    void spare_return(int, uint64_t) { ++returned; }
    bool spare_release(int, int) {
        ++released;
        resident = false;
        return true;
    }
};

struct Peer {
    int holds = 1;
    void unhold(int layer, int expert) {
        check(layer == 2 && expert == 3, "released a different expert");
        --holds;
    }
};

void test_recovery() {
    const XSwap promotion{2, 3, 4, 2, 5, 128, true, true, true};
    for (int failure = 0; failure < 3; ++failure) {
        Source src;
        Peer peer;
        XSwap x = promotion;
        if (!failure) x.cancel(src, peer);
        else {
            src.can_land = failure != 2;
            check(!x.accept_eviction(failure == 2, src, peer), "failed eviction accepted");
        }
        check(!src.resident && src.returned == 1 && peer.holds == 0, "cancel leaked a hold or spare");
    }
    for (bool other_copy : {false, true}) {
        Source src;
        src.resident = other_copy;
        Peer peer;
        XSwap x = promotion;
        check(x.accept_eviction(!other_copy, src, peer), "valid victim copy dropped");
        check(peer.holds == 1 && src.resident, "victim or hold was lost before refill");
        int32_t mapping = -1;
        check(!x.restore(src, peer, mapping, [] { return false; }), "unverified GPU slot accepted");
        check(mapping == -1 && src.resident && peer.holds == 1, "premature publication");
        check(x.restore(src, peer, mapping, [] { return true; }), "verified restoration failed");
        check(mapping == 5 && peer.holds == 0 && src.resident == other_copy, "lost slot or independent RAM copy");
        check(src.returned + src.released == 1, "wrong spare count");
    }
    Source src;
    Peer peer;
    XSwap x = promotion;
    x.p2p = false;
    x.cancel(src, peer);
    check(peer.holds == 1, "released a hold that the swap did not acquire");
}
}  // namespace

int main() {
    int allocations = 0;
    auto allocate = [&] { return ++allocations == 1; };
    check(swap_path(false, false, allocate) == SwapPath::inline_copy, "drain deferred");
    check(swap_path(true, true, allocate) == SwapPath::direct && !allocations, "pinned path allocated");
    check(swap_path(true, false, allocate) == SwapPath::staged, "pageable path skipped staging");
    check(swap_path(true, false, allocate) == SwapPath::inline_copy, "failed allocation deferred pageable copy");
    int drains = 0;
    auto drain = [&] { return ++drains == 1; };
    check(swap_fence(true, drain) == SwapFence::event && !drains, "valid event drained");
    check(swap_fence(false, drain) == SwapFence::drained, "failed event did not drain");
    check(swap_fence(false, drain) == SwapFence::failed, "failed drain allowed reuse");
    test_recovery();
}
