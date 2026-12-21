// tests/core/peer_balance_test.cpp - peer rank striping, load-aware promotion, rebalancing, and group sizing tests.
#include "basalt/core/tier_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace basalt::core::policy;

namespace {

int g_fail = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_fail;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

}  // namespace

int main() {
    // 1. peer_stripe_share: bandwidth-proportional striping with slow-peer and non-uniform-blob banded fallback
    CHECK(peer_stripe_share(0.0, 1000.0) == 0.0);
    CHECK(peer_stripe_share(1000.0, 0.0) == 0.0);
    CHECK(peer_stripe_share(1000.0, 1000.0, /*uniform_blobs=*/false) == 0.0);
    CHECK(peer_stripe_share(500.0, 1000.0, /*uniform_blobs=*/false) == 0.0);
    CHECK(peer_stripe_share(1000.0, 399.0) == 0.0);
    CHECK(std::fabs(peer_stripe_share(1000.0, 400.0) - (400.0 / 1400.0)) < 1e-9);
    CHECK(std::fabs(peer_stripe_share(1000.0, 500.0) - (1.0 / 3.0)) < 1e-9);
    CHECK(std::fabs(peer_stripe_share(1000.0, 1000.0) - 0.5) < 1e-9);
    CHECK(std::fabs(peer_stripe_share(500.0, 1000.0) - (2.0 / 3.0)) < 1e-9);

    // 2. place_of_rank with peer_share: exact slot-count conservation and GPU-prefix invariance across all plans
    for (int mp : {0, 10, 80, 115}) {
        for (int pp : {0, 7, 46, 133}) {
            for (int rp : {0, 100, 251, 384}) {
                const Homes h = plan_homes(384, mp, pp, rp, -1);
                const int gpu_n = (h.main > 0 ? h.main : std::min(115, h.ram)) + h.peer;
                for (double ps : {0.0, 0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 1.0}) {
                    int n[4] = {0, 0, 0, 0};
                    for (int r = 0; r < 384; ++r) {
                        const Place pl = place_of_rank(h, 115, r, ps);
                        ++n[(int) pl];
                        if (r >= gpu_n) CHECK(pl != Place::Main && pl != Place::Peer);
                    }
                    CHECK(n[(int) Place::Main] == h.main);
                    CHECK(n[(int) Place::Peer] == h.peer);
                    CHECK(n[(int) Place::Ram] == h.ram);
                    CHECK(n[(int) Place::File] == h.file);
                }
            }
        }
    }

    // Symmetric 0.50 striping: peer takes rank 0 (offsetting main-card shared-expert work), alternating P, M, P, M...
    {
        const Homes h = plan_homes(384, 115, 133, 400, -1);   // copies-only on main (main=0, peer=133, ram=251)
        CHECK(h.main == 0 && h.peer == 133 && h.ram == 251);
        CHECK(place_of_rank(h, 115, 0, 0.5) == Place::Peer);
        CHECK(place_of_rank(h, 115, 1, 0.5) == Place::Ram);
        CHECK(place_of_rank(h, 115, 2, 0.5) == Place::Peer);
        CHECK(place_of_rank(h, 115, 3, 0.5) == Place::Ram);
        // After 115 pairs (ranks 0..229), remaining 18 peer slots fill ranks 230..247, then cold RAM starts at 248.
        CHECK(place_of_rank(h, 115, 229, 0.5) == Place::Ram);
        CHECK(place_of_rank(h, 115, 230, 0.5) == Place::Peer);
        CHECK(place_of_rank(h, 115, 247, 0.5) == Place::Peer);
        CHECK(place_of_rank(h, 115, 248, 0.5) == Place::Ram);
    }

    // Asymmetric 2:1 (peer_share = 1/3): faster main card takes rank 0 and 2 of every 3 top ranks.
    {
        const Homes h = plan_homes(384, 60, 30, 300, -1);
        CHECK(h.main == 60 && h.peer == 30 && h.ram == 294);
        CHECK(place_of_rank(h, 60, 0, 1.0 / 3.0) == Place::Main);
        CHECK(place_of_rank(h, 60, 1, 1.0 / 3.0) == Place::Peer);
        CHECK(place_of_rank(h, 60, 2, 1.0 / 3.0) == Place::Main);
        CHECK(place_of_rank(h, 60, 3, 1.0 / 3.0) == Place::Main);
        CHECK(place_of_rank(h, 60, 4, 1.0 / 3.0) == Place::Peer);
        CHECK(place_of_rank(h, 60, 90, 1.0 / 3.0) == Place::Ram);
    }

    // Single GPU (h.peer == 0): peer_share > 0 leaves placement untouched.
    {
        const Homes h = plan_homes(384, 34, 0, 305, -1);
        for (int r = 0; r < 384; ++r) CHECK(place_of_rank(h, 59, r, 0.5) == place_of_rank(h, 59, r, 0.0));
    }

    // 3. prefer_peer_promotion: recency, bandwidth ratio, load skew, and unsigned-overflow safety
    CHECK(prefer_peer_promotion(500, 100, false, 1000.0, 1000.0, 5.0f, 20.0f));
    CHECK(!prefer_peer_promotion(100, 100 + kPeerMoveAge, true, 0.0, 1000.0, 10.0f, 0.0f));
    CHECK(prefer_peer_promotion(100, 100 + kPeerMoveAge + 1, true, 0.0, 1000.0, 10.0f, 0.0f));
    // Symmetric cards, equal age and hits: favors peer due to main-card fixed overhead offset.
    CHECK(prefer_peer_promotion(500, 500, true, 1000.0, 1000.0, 10.0f, 10.0f));
    // Symmetric cards, peer heavily overloaded: favors main at equal age.
    CHECK(!prefer_peer_promotion(500, 500, true, 1000.0, 1000.0, 6.0f, 16.0f));
    // Symmetric cards, peer victim much hotter than main victim: preserves cache hit rate (favors main).
    CHECK(!prefer_peer_promotion(900, 100, true, 1000.0, 1000.0, 14.0f, 8.0f));
    // Slow peer (4:1): requires large age advantage before promoting to peer.
    CHECK(!prefer_peer_promotion(500, 900, true, 1000.0, 250.0, 10.0f, 2.0f));
    CHECK(prefer_peer_promotion(100, 2000, true, 1000.0, 250.0, 10.0f, 2.0f));
    // Non-uniform per-expert blob layers fall back to the legacy conservative age threshold even on symmetric cards.
    CHECK(!prefer_peer_promotion(500, 500, true, 1000.0, 1000.0, 10.0f, 10.0f, /*uniform_blobs=*/false));
    CHECK(!prefer_peer_promotion(100, 100 + kPeerMoveAge, true, 1000.0, 1000.0, 14.0f, 4.0f, /*uniform_blobs=*/false));
    CHECK(prefer_peer_promotion(100, 100 + kPeerMoveAge + 1, true, 1000.0, 1000.0, 10.0f, 10.0f, /*uniform_blobs=*/false));
    // Extreme timestamp difference never overflows.
    CHECK(prefer_peer_promotion(0, std::numeric_limits<uint64_t>::max() - 10, true, 1000.0, 1000.0, 10.0f, 10.0f));
    CHECK(!prefer_peer_promotion(std::numeric_limits<uint64_t>::max() - 10, 0, true, 1000.0, 1000.0, 10.0f, 10.0f));

    // 4. peer_rebalance_dir: scale-invariant main-overload offload only (never evicts hot peer experts to RAM)
    CHECK(peer_rebalance_dir(0.0, 1000.0, 20.0f, 0.0f) == 0);
    CHECK(peer_rebalance_dir(1000.0, 1000.0, 10.0f, 11.5f) == 0);
    CHECK(peer_rebalance_dir(1000.0, 1000.0, 14.0f, 10.0f) == 1);
    // Wide decode windows (e.g. T=16, nu~90): balanced/peer-heavy layers stay quiet instead of thrashing peer -> RAM.
    CHECK(peer_rebalance_dir(1000.0, 1000.0, 30.0f, 60.0f) == 0);
    CHECK(peer_rebalance_dir(1000.0, 1000.0, 44.0f, 46.0f) == 0);
    CHECK(peer_rebalance_dir(1000.0, 1000.0, 50.0f, 40.0f) == 1);
    CHECK(peer_rebalance_dir(1000.0, 1000.0, 8.0f, 13.0f) == 0);
    // Asymmetric 2:1 (ratio = 0.5): 6 peer experts count as 12 main-equivalent experts.
    CHECK(peer_rebalance_dir(1000.0, 500.0, 10.0f, 6.0f) == 0);
    CHECK(peer_rebalance_dir(1000.0, 500.0, 10.0f, 8.0f) == 0);
    CHECK(peer_rebalance_dir(1000.0, 500.0, 14.0f, 4.0f) == 1);
    CHECK(peer_rebalance_dir(1000.0, 500.0, 62.0f, 28.0f) == 1);
    CHECK(peer_rebalance_dir(1000.0, 500.0, 55.0f, 35.0f) == 0);

    // 5. peer_groups: preserves legacy 2*T+1 when peer_share <= 0 (banded/slow peers) and scales up to 24 when striped
    CHECK(peer_groups(0) == 1);
    CHECK(peer_groups(1) == 3);
    CHECK(peer_groups(2) == 5);
    CHECK(peer_groups(3) == 7);
    CHECK(peer_groups(6) == 13);
    CHECK(peer_groups(1, 0.0) == 3);
    CHECK(peer_groups(3, 0.0) == 7);
    CHECK(peer_groups(1, 0.5) == 8);
    CHECK(peer_groups(2, 0.5) == 16);
    CHECK(peer_groups(3, 0.5) == 24);
    CHECK(peer_groups(6, 0.5) == 24);
    CHECK(peer_groups(8, 0.5) == 24);
    CHECK(peer_groups(1, 1.0 / 3.0) == 6);
    CHECK(peer_groups(3, 1.0 / 3.0) == 16);
    CHECK(peer_groups(6, 1.0 / 3.0) == 24);

    if (g_fail) {
        std::fprintf(stderr, "peer_balance_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("peer_balance_test: ok\n");
    return 0;
}
