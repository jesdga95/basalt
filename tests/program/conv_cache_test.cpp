// tests/program/conv_cache_test.cpp - the conversation cache's retention policy: the shared root survives,
// the leaves rotate by least recent use.
//
// The scenarios, in the serve loop's terms (src/program/serve): checkpoints are a prefix chain - stamps[0] is
// the root, the deepest point every request so far has shared (the end of the system prompt, in practice).
// A stamp advances on creation, when a new checkpoint lands on an existing length, and when a request
// mounts through the checkpoint.
//
//   1. one conversation over its budget: the oldest leaf leaves - with fresh stamps in creation order this
//      is exactly the previous first-in-first-out behaviour;
//   2. the root survives arbitrarily many newer checkpoints however old its stamp is;
//   3. a mount advances a checkpoint's stamp and the rotation then takes a different leaf;
//   4. a one-slot budget has no room for root and leaf, so the pin is off and the oldest leaves (the
//      newest point stays, as before);
//   5. the policy is pure: the same stamps, the same victim;
//   6. a pool shared by every chain: sized by its bytes, never past what the chains can hold, and its victim the least
//      recently used checkpoint across the chains, a chain's root only when nothing else is left.
#include "basalt/core/conversation_cache.hpp"
#include "basalt/program/conv_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::program::conv_cache::eviction_victim;
using basalt::program::conv_cache::pool_checkpoints;
using basalt::program::conv_cache::pool_grow_add;
using basalt::program::conv_cache::pool_initial;
using basalt::program::conv_cache::pool_most;
using basalt::program::conv_cache::pool_victim;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int run_conv_cache_test() {
    std::printf("conv_cache_test\n");
    {
        const std::vector<uint64_t> stamps = {1, 2, 3, 4, 5, 6, 7};   // chat A: root + six turns, one over
        check(eviction_victim(stamps.data(), stamps.size(), 6) == 1,
              "over budget with fresh stamps: the oldest leaf leaves (the FIFO it was)");
    }
    {
        // chat B mounts through the root long after it was created; its stamp stays ancient
        const std::vector<uint64_t> stamps = {1, 100, 101, 102, 103, 104, 105};
        const size_t v = eviction_victim(stamps.data(), stamps.size(), 6);
        check(v == 1, "the root's stale stamp never makes it the victim");
        check(v != 0, "the root - the shared prefix - is never the victim");
    }
    {
        // the same chain after mounting checkpoint 1: its stamp jumps, the rotation moves to the next leaf
        const std::vector<uint64_t> stamped = {1, 8, 3, 4, 5, 6, 7};
        check(eviction_victim(stamped.data(), stamped.size(), 6) == 2,
              "after a mount, the rotation takes the next least recently used leaf");
    }
    {
        const std::vector<uint64_t> stamps = {1, 90, 91, 92};
        check(eviction_victim(stamps.data(), stamps.size(), 2) == 1,
              "a two-slot budget keeps root + newest and drops the leaf in between");
        check(eviction_victim(stamps.data(), stamps.size(), 1) == 0,
              "a one-slot budget has no pin: the oldest leaves, the newest point stays");
    }
    {
        const std::vector<uint64_t> stamps = {7, 3, 3, 5};
        const size_t a = eviction_victim(stamps.data(), stamps.size(), 4);
        const size_t b = eviction_victim(stamps.data(), stamps.size(), 4);
        check(a == 1 && b == 1, "ties among equally stale leaves: the earlier index, deterministically");
    }
    {
        const uint64_t mib = 1ull << 20;
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 64) == 31, "a 4 GiB pool of 128 MiB checkpoints: 32 fit, one for the save");
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 0) == 6, "one chain: never past --prompt-cache");
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 1) == 9, "one slot: the solo chain and slot 0's three, no chain set aside");
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 2) == 18, "two slots: two chains of --prompt-cache, three per slot");
        check(pool_most(6, 0) == 6 && pool_most(6, 1) == 9 && pool_most(6, 2) == 18 && pool_most(0, 1) == 0,
              "the chains' limit: more slots never hold fewer");
        check(pool_checkpoints(200 * mib, 128 * mib, 6, 8) == 0, "a pool of fewer than two checkpoints: 0");
        check(pool_checkpoints(0, 0, 6, 4) == 24, "checkpoints of no bytes: the chains' own limit");
        check(pool_checkpoints(4096 * mib, 128 * mib, 0, 4) == 0, "--prompt-cache 0: none");
    }
    {
        const std::vector<std::vector<uint64_t>> chains = {{1, 9, 12}, {}, {2, 5}, {3}};
        const auto v = pool_victim(chains);
        check(v.first == 2 && v.second == 1, "across chains: the least recently used checkpoint that is no root");
        const std::vector<std::vector<uint64_t>> roots = {{4}, {}, {2}, {3}};
        const auto r = pool_victim(roots);
        check(r.first == 2 && r.second == 0, "only roots left: the least recently used root");
        const auto e = pool_victim({{}, {}});
        check(e.first == 2, "every chain empty: none");
    }
    {
        check(pool_initial(256, false) == 256, "fixed pool reserves full limit up front");
        check(pool_initial(256, true) == 4, "growing pool starts with the small seed");
        check(pool_initial(2, true) == 2, "growing pool never exceeds max_pool");
        check(pool_grow_add(4, 256, 4, 100) == 0, "no growth when reserved already covers need");
        check(pool_grow_add(4, 256, 5, 100) == 4, "growth allocates in a four-block step");
        check(pool_grow_add(4, 6, 6, 100) == 2, "growth clamps to max_pool");
        check(pool_grow_add(4, 256, 12, 3) == 3, "growth clamps to RAM-allowed fit");
        check(pool_grow_add(4, 256, 12, 0) == 0, "growth stops when RAM fit is zero");
    }
    {
        using Alloc = basalt::core::CheckpointBytes::allocator_type;
        constexpr size_t kBlock = 2ull << 20;
        const size_t base = Alloc::reserved_bytes();
        check(Alloc::reserve(kBlock, 6), "reserve six unpinned blocks for shrink test");
        check(Alloc::reserved_bytes() == base + 6 * kBlock, "reserved_bytes counts all six blocks");
        basalt::core::CheckpointBytes held(kBlock);
        const size_t freed = Alloc::release_reserved_spare(kBlock, 2);
        check(freed == 4, "release_reserved_spare frees only unsplit free blocks down to keep_count");
        check(Alloc::reserved_bytes() == base + 2 * kBlock, "reserved_bytes matches remaining two blocks");
        held.clear();
        held.shrink_to_fit();
        check(Alloc::release_reserved_spare(kBlock, 0) == 2, "release_reserved_spare frees remaining blocks once released");
        check(Alloc::reserved_bytes() == base, "reserved_bytes returns to baseline after cleanup");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
