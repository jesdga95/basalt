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
#include "program/serve/prompt_parts.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::program::conv_cache::eviction_victim;
using basalt::program::conv_cache::pool_checkpoints;
using basalt::program::conv_cache::pool_most;
using basalt::program::conv_cache::pool_victim;
using basalt::program::conv_cache::pool_only_fits_roots;
using basalt::program::conv_cache::slot_checkpoints;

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
        using basalt::program::serve::park_strides_fit;
        ConversationCache cache(4096, 4);
        SavedConversation parked;
        parked.live.ids = {1, 2, 3};
        parked.live.state_a.assign(512, 1);
        check(cache.put(std::move(parked), 0), "budgeted park before retaining cells");
        std::vector<ConversationKv> cells(1);
        cells.front().k.resize(1024, 1);
        cache.retain(std::move(cells), 3);
        const size_t room = cache.prefault_room(), kept = cache.retained_bytes(), held = 64;
        check(kept > 1 && room > held, "retained cells and room for another park");
        check(park_strides_fit(cache, room - held - 1, 1, held, false) &&
              !park_strides_fit(cache, room - held, 1, held, true),
              "an optional stride cannot be the reason to discard retained cells");
        const size_t need = room - held + 1;
        check(park_strides_fit(cache, need, kept - 1, held, true) &&
              !park_strides_fit(cache, need, kept, held, true) &&
              !park_strides_fit(cache, need, kept - 1, held, false),
              "count only inevitable reuse eviction, keeping held bytes and other parks charged");
        check(!park_strides_fit(cache, SIZE_MAX, 1, held, true) &&
              !park_strides_fit(cache, need, 1, SIZE_MAX, true), "overflow cannot admit a stride");
        auto reserve = cache.prefault_counter();
        reserve->store(128);
        check(!park_strides_fit(cache, room - held, 1, held, true) &&
              park_strides_fit(cache, room - held - 129, 1, held, true),
              "a prefault reserve cannot be the reason to displace retained cells");
        reserve->store(0);
        check(cache.retained_bytes() == kept && cache.make_room(need + kept - 1, held) &&
              !cache.retained_bytes() && !cache.evictions() && cache.size() == 1,
              "the room check is read-only and the capture preserves the other park");
        check(!park_strides_fit(cache, cache.prefault_room() + 1, 1, 0, true),
              "without retained cells the other park is never credited");
    }
    {
        using namespace basalt::core;
        using basalt::program::serve::can_handoff_checkpoints;
        using basalt::program::serve::handoff_checkpoints;
        using basalt::program::serve::park_checkpoint_bytes;
        using basalt::program::serve::put_ram_image;
        std::vector<ConversationCheckpoint> checks(2);
        checks.reserve(8);
        checks[0].source = ConversationCheckpoint::kRoot;
        checks[0].ids = {7};
        checks[0].state_a.assign(1024, 1);
        checks[1].ids = {7, 8};
        checks[1].state_a.assign(1024, 2);
        checks[1].used = 42;
        checks[1].anchor = true;
        check(can_handoff_checkpoints(checks, 0) && !can_handoff_checkpoints(checks, 1),
              "only a full switch may hand off the chain");
        const auto* root = checks[0].state_a.data();
        const auto* turn = checks[1].state_a.data();
        SavedConversation copied;
        copied.checkpoints = checks;
        const auto moved = park_checkpoint_bytes(checks, true);
        const auto copy = park_checkpoint_bytes(checks, false);
        const size_t entries = checks.size() * sizeof(ConversationCheckpoint);
        const size_t payload = checks[0].bytes() + checks[1].bytes();
        check(moved.image == copied.bytes() && moved.allocation == entries,
              "handoff charges the full image but allocates only the checkpoint entries");
        check(copy.image == payload && copy.allocation == payload, "copy keeps its payload estimate");
        constexpr size_t floor = 4096, capture = 1024;
        const size_t free_ram = floor + capture + entries;
        check(conversation_memory_admit(free_ram, capture + moved.allocation, floor) &&
              !conversation_memory_admit(free_ram - 1, capture + moved.allocation, floor) &&
              !conversation_memory_admit(free_ram, capture + copy.allocation, floor),
              "an exact RAM fit admits a handoff without another copy of the payload");
        {
            auto with_stride = checks;
            with_stride[1].source = ConversationCheckpoint::kPeriodic;
            basalt::program::serve::StridesAside<ConversationCheckpoint> aside(with_stride);
            const auto root_only = park_checkpoint_bytes(with_stride, true);
            const auto stride = park_checkpoint_bytes(aside.strides, true);
            check(root_only.image + stride.image == moved.image && root_only.allocation + stride.allocation == entries &&
                  root_only.allocation == sizeof(ConversationCheckpoint),
                  "optional strides add their payload to the image and only their entries to fresh RAM");
        }
        ConversationCache cache(copied.bytes(), 1);
        size_t bytes = 0;
        check(!put_ram_image(cache, {}, 1, &checks, bytes) && cache.size() == 0 && checks.size() == 2 &&
              checks[0].state_a.data() == root && checks[1].state_a.data() == turn,
              "a held byte over budget returns both buffers to the live chain");
        check(put_ram_image(cache, {}, 0, &checks, bytes) && checks.empty() &&
              bytes == copied.bytes() && bytes == cache.bytes(),
              "the park fits the copy budget despite spare live chain capacity");
        const auto match = cache.best(std::vector<int32_t>{7, 8, 9}, {}, 0);
        check(!match.live && match.tokens == 2, "a parked turn still matches its continuation");
        if (cache.size()) {
            auto image = cache.take(0);
            checks = std::move(image.checkpoints);
            check(checks.size() == 2 && checks[0].source == ConversationCheckpoint::kRoot &&
                  checks[0].state_a.data() == root && checks[1].state_a.data() == turn &&
                  checks[1].state_a == copied.checkpoints[1].state_a && checks[1].used == 42 && checks[1].anchor,
                  "restore keeps both allocations in order with their stamps and anchor");
            ConversationCache untiered(0, 0);
            SavedConversation slot;
            handoff_checkpoints(checks, slot.checkpoints);
            untiered.put_slot(std::move(slot), 1);
            const auto saved = untiered.take(0);
            check(checks.empty() && saved.checkpoints.size() == 2 && saved.checkpoints[1].state_a.data() == turn,
                  "the single untiered park takes the same buffers");
        }
        auto& chain = copied.checkpoints;
        chain[1].stage_parts.emplace_back();
        check(!can_handoff_checkpoints(chain, 0), "a split state stays on the copy path");
        chain.resize(1);
        chain[0].ids.reserve(32);
        check(!can_handoff_checkpoints(chain, 0), "a buffer with spare capacity stays on the copy path");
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
        std::vector<ConversationDrop> causes;
        const auto note = [&](const SavedConversation&, ConversationDrop cause) { causes.push_back(cause); };
        ConversationCache single(budget, 1);
        single.on_drop(note);
        check(single.put(branch(1)) && single.put(branch(2)) &&
                  causes == std::vector<ConversationDrop>{ConversationDrop::Count},
              "two branches fit the byte budget when the prefix counts once, so only the count forces a drop");
        causes.clear();
        ConversationCache cache(budget, 2);
        cache.on_drop(note);
        check(cache.put(branch(1)) && cache.put(branch(2)) && cache.size() == 2 && cache.bytes() == budget,
              "only the immutable host payload is shared in the budget");
        const auto held = cache.take(0);
        check(cache.bytes() == one && !cache.make_room(one, held.charge()),
              "taking one owner leaves the prefix charged, unrelated data still needs room");
        check(cache.put(branch(3), held.charge()) && cache.size() == 1 && cache.bytes() == one,
              "exchange evicts the old branch and accounts for the held prefix once");
        check(causes == std::vector<ConversationDrop>{ConversationDrop::Budget},
              "a held branch can force a budget drop while the count still fits");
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
        check(slot_checkpoints(1) == 3 && slot_checkpoints(6) == 6 && slot_checkpoints(12) == 12,
              "a slot keeps at least three checkpoints, and up to --prompt-cache");
        check(pool_most(6, 0) == 6 && pool_most(6, 1) == 9 && pool_most(6, 2) == 18 && pool_most(0, 1) == 0,
              "the chains' pool bound stays unchanged for default two-slot startup");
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
        const uint64_t stamps[]{3, 1, 2, 4};
        check(eviction_victim(stamps, 4, 3, 1, 0) == 2,
              "the system root and an earlier anchor survive while turn ends rotate");
        check(eviction_victim(stamps, 4, 2, 1, 0) == 2,
              "a two-checkpoint budget still protects the declared system root");
        const uint64_t two[]{1, 2, 3};
        check(eviction_victim(two, 3, 2, 1, 0) == 0,
              "a two-checkpoint budget gives the system root priority over the early anchor");
        check(pool_victim({{1, 0, 3}, {2}}, {1, 0}) == std::pair<size_t, size_t>{0, 0},
              "global pool pressure evicts an early anchor before a declared system root");
    }
    {
        const uint64_t mib = 1ull << 20;
        const size_t pool = pool_checkpoints(4096 * mib, 800 * mib, 6, 4);
        check(pool == 4 && pool_only_fits_roots(pool, 4), "one root per slot can fill the reserved pool");
        const auto v = pool_victim({{1}, {2}, {3}, {4, 5}});
        check(v.first == 3 && v.second == 1, "without an idle slot, roots stay protected");
        const std::vector<bool> idle{true, true, false, false};
        using Victim = std::pair<size_t, size_t>;
        check(pool_victim({{1}, {2}, {3}, {4, 5}}, {}, idle, 5) == Victim{0, 0},
              "an idle root makes room for the only turn just saved");
        check(pool_victim({{3}, {2}, {1}, {4, 5}}, {}, idle, 5) == Victim{1, 0},
              "the oldest eligible root leaves, not the active slot's root");
        check(pool_victim({{1}, {2}, {3}, {4, 5}}, {}, idle, 6) == Victim{3, 1},
              "an older turn still goes before a root");
        check(pool_victim({{1}, {2, 4}, {3}, {5, 6}}, {}, idle, 6) == Victim{1, 1},
              "an older non-root leaves first");
        check(pool_victim({{1}, {2}, {3}, {5, 4}}, {0, 0, 0, 1}, idle, 5) == Victim{0, 0},
              "the saved turn can precede the declared root");
        const size_t room = pool_checkpoints(4800 * mib, 800 * mib, 6, 4);
        check(room == 5 && !pool_only_fits_roots(room, 4), "one turn fits past the roots and the save block");
        check(pool_only_fits_roots(3, 4) && !pool_only_fits_roots(2, 1) && !pool_only_fits_roots(0, 4),
              "a smaller active pool can fill with roots; solo and disabled pools stay quiet");
    }
    {
        // Default two-slot pool bound (18 checkpoints for prompt-cache 6) stays unchanged, while a slot uses spare
        // capacity up to slot_checkpoints(6) so shortening an older message still finds an earlier turn checkpoint.
        const uint64_t mib = 1ull << 20;
        const size_t pool_cap = pool_checkpoints(4096 * mib, 41 * mib, 6, 2);
        const size_t per_slot = slot_checkpoints(6);
        check(pool_cap == 18 && per_slot == 6, "default two-slot pool stays 18 while a slot may keep up to 6");
        std::vector<std::vector<uint64_t>> chains = {{1}, {2}};   // two roots, plenty of spare room inside pool_cap
        uint64_t stamp = 3;
        const auto total = [&] {
            size_t n = 0;
            for (const auto& c : chains) n += c.size();
            return n;
        };
        for (int turn = 0; turn < 5; ++turn) {
            while (chains[1].size() >= per_slot)
                chains[1].erase(chains[1].begin() + (std::ptrdiff_t) eviction_victim(chains[1].data(), chains[1].size(), (int64_t) per_slot));
            chains[1].push_back(stamp++);
            while (total() > pool_cap) {
                const auto [vc, vi] = pool_victim(chains);
                chains[vc].erase(chains[vc].begin() + (std::ptrdiff_t) vi);
            }
        }
        // Shorten history three turns back (dropping the 3 newest turn ends): an earlier turn end remains past root.
        check(chains[1].size() == 6 && chains[1].size() - 3 > 1, "slot keeps earlier turns inside spare pool capacity");
        // Under a tight cap (e.g. 5 checkpoints total), pool_victim still holds the total at or below the cap.
        std::vector<std::vector<uint64_t>> tight = {{1}, {2}};
        const size_t tight_cap = 5;
        for (int turn = 0; turn < 5; ++turn) {
            while (tight[1].size() >= per_slot)
                tight[1].erase(tight[1].begin() + (std::ptrdiff_t) eviction_victim(tight[1].data(), tight[1].size(), (int64_t) per_slot));
            tight[1].push_back(stamp++);
            size_t tn = tight[0].size() + tight[1].size();
            while (tn > tight_cap) {
                const auto [vc, vi] = pool_victim(tight);
                tight[vc].erase(tight[vc].begin() + (std::ptrdiff_t) vi);
                --tn;
            }
        }
        check(tight[0].size() + tight[1].size() == tight_cap && tight[1].size() == 4,
              "under a capped pool the slot uses spare room without exceeding the cap");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
