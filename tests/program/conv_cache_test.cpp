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
#include "basalt/core/conversation_memory.hpp"
#include "basalt/program/conv_cache.hpp"
#include "program/serve/park_checkpoints.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::program::conv_cache::eviction_victim;
using basalt::program::conv_cache::pool_checkpoints;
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
        using namespace basalt::core;
        using basalt::program::serve::can_handoff_checkpoints;
        using basalt::program::serve::put_ram_image;
        std::vector<ConversationCheckpoint> checks(1);
        checks[0].ids = {7, 8};
        checks[0].state_a.assign(1024, 0);
        checks[0].used = 42;
        checks[0].anchor = true;
        check(can_handoff_checkpoints(checks, 0) && !can_handoff_checkpoints(checks, 2),
              "only a full switch may hand off the chain");
        const auto moved = basalt::program::serve::park_checkpoint_bytes(checks, true);
        const auto copy = basalt::program::serve::park_checkpoint_bytes(checks, false);
        constexpr size_t entries = sizeof(ConversationCheckpoint), floor = 4096;
        check(moved.image == entries + checks[0].bytes() && moved.allocation == entries &&
              conversation_memory_admit(floor + entries, moved.allocation, floor) &&
              !conversation_memory_admit(floor + entries - 1, moved.allocation, floor) &&
              !conversation_memory_admit(floor + entries, copy.allocation, floor),
              "transferred payload counts toward cache capacity without needing a second copy in free RAM");
        auto* state = checks[0].state_a.data();
        ConversationCache cache(1 << 20, 2);
        size_t bytes = 0;
        check(!put_ram_image(cache, {}, 1 << 20, &checks, bytes) && checks.size() == 1 &&
              checks[0].state_a.data() == state, "refusing the image restores the outgoing chain");
        check(put_ram_image(cache, {}, 0, &checks, bytes) && checks.empty() && bytes == cache.bytes() && bytes == moved.image,
              "RAM park takes the entire chain and charges the saved image");
        const auto image = cache.take(0);
        check(image.checkpoints.size() == 1 && image.checkpoints[0].used == 42 &&
              image.checkpoints[0].anchor && image.checkpoints[0].state_a.data() == state,
              "handoff preserves the state allocation, anchor and stamp");
    }
    {
        using namespace basalt::core;
        static int locks = 0, unlocks = 0;
        const HostRangeLock hook{
            [](const void*, size_t n) { ++locks; return n / 2; },
            [](const void*, size_t n) { if (n == 32) ++unlocks; }
        };
        ConversationCache cache(1 << 20, 2);
        cache.set_lock(&hook, 1024);
        auto prefix = std::make_shared<ConversationPrefix>();
        prefix->storage.resize(64);
        size_t cost = 0;
        for (int id : {1, 2}) {
            SavedConversation image;
            image.live.ids = {42, id};
            image.kv.resize(1);
            image.kv[0].prefix = prefix;
            cost += image.bytes();
            check(cache.put(std::move(image)), "shared prefix park admitted");
        }
        check(cache.bytes() == cost && cache.locked_bytes() == 32 && cache.lock_skipped_bytes() == 32 && locks == 1,
              "shared storage counts in both images but is locked only once");
        (void) cache.take(0);
        check(cache.locked_bytes() == 32 && !unlocks, "first image leaves the shared lock intact");
        cache.clear();
        check(cache.locked_bytes() == 0 && unlocks == 1, "last image releases the actual partial lock");
    }
    {
        using namespace basalt::core;
        auto prefix = std::make_shared<ConversationPrefix>();
        prefix->storage.resize(64);
        prefix->host_copy = true;
        const auto branch = [&](int id) {
            SavedConversation image;
            image.live.ids = {42, id};
            image.kv.resize(1);
            image.kv[0].prefix = prefix;
            return image;
        };
        const size_t one = branch(1).bytes(), budget = 2 * one - prefix->storage.size();
        ConversationCache cache(budget, 2);
        check(cache.put(branch(1)) && cache.put(branch(2)) && cache.size() == 2 && cache.bytes() == budget,
              "only the immutable host payload is shared in the budget");
        const auto held = cache.take(0);
        check(cache.bytes() == one && !cache.make_room(one, held.charge()),
              "taking one owner leaves the prefix charged, unrelated data still needs room");
        check(cache.put(branch(3), held.charge()) && cache.size() == 1 && cache.bytes() == one,
              "exchange evicts the old branch and accounts for the held prefix once");
        check(cache.clear() == one && cache.bytes() == 0, "the last cached owner releases its whole charge");
    }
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
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
