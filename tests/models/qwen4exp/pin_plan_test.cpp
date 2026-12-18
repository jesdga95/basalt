// tests/models/qwen4exp/pin_plan_test.cpp - the host bytes a server locks after the expert cache is sized, which the
// cache's estimate charges: the checkpoint pool as the start reserves it (every session's part, the chains' demand, the
// save's block) and the RAM copy of the experts under each residency mode, loan, peer tier and RAM bound (host only).
#include "models/qwen4exp/load/pin_plan.hpp"

#include <cstdio>

using namespace basalt::models::qwen4exp::generate;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30;

    // the checkpoint pool: one session's 63 MiB part, the solo chain and one batch slot
    const uint64_t demand_blocks = basalt::program::conv_cache::pool_most(1, 1, 3) + 1;
    const CheckpointBlocks cp = checkpoint_blocks(63 * MiB, {63 * MiB}, 4096 * MiB, 1, 1, 3);
    check(cp.keep == demand_blocks && cp.pinned == 63 * MiB * demand_blocks,
          "the chains' demand and the save's block, under a larger limit");
    const CheckpointBlocks big = checkpoint_blocks(63 * MiB, {63 * MiB}, 1ull << 40, 1, 1, 3);
    check(big.pinned == cp.pinned, "a larger limit the chains cannot fill changes nothing");
    const CheckpointBlocks bind = checkpoint_blocks(63 * MiB, {63 * MiB}, 4096 * MiB, 64, 64, 3);
    check(bind.pool == 4096 / 63 - 1 && bind.pinned == 63 * MiB * (4096 / 63), "a binding limit: what it fits, the save's block in it");
    const CheckpointBlocks split = checkpoint_blocks(90 * MiB, {60 * MiB, 30 * MiB}, 4096 * MiB, 1, 1, 3);
    check(split.pinned == 90 * MiB * demand_blocks, "a layer split: every stage's part, as many blocks of each");
    const CheckpointBlocks small = checkpoint_blocks(63 * MiB, {0}, 4096 * MiB, 1, 1, 3);
    check(small.pool > 0 && small.pinned == 0, "a part too small to pool is not locked");
    check(checkpoint_blocks(63 * MiB, {63 * MiB}, 100 * MiB, 1, 1, 3).pool == 0, "a limit under two checkpoints: no pool");
    check(checkpoint_blocks(63 * MiB, {63 * MiB}, 4096 * MiB, 0, 1, 3).pinned == 0, "checkpoints off");
    // the serve start's top-up: the load's blocks counted in its own (larger) checkpoints, the rest at that size
    const CheckpointBlocks solo = checkpoint_blocks(63 * MiB, {60 * MiB}, 4096 * MiB, 1, 0, 3);
    const uint64_t sb = 63 * MiB + 4108;
    const size_t serve_pool = basalt::program::conv_cache::pool_checkpoints(4096 * MiB, sb, 1, 4, 3);
    const uint64_t have = solo.pinned / sb;
    check(checkpoint_topup(solo.pinned, sb, 4096 * MiB, 1, 4, 3) == (serve_pool + 1 - have) * sb && have < solo.keep,
          "the top-up is in the serve's checkpoint size, the load's smaller blocks counted in it");
    check(checkpoint_topup(1ull << 40, sb, 4096 * MiB, 1, 4, 3) == 0, "a load that holds them all: no top-up");
    check(checkpoint_topup(0, sb, 100 * MiB, 1, 4, 3) == 0, "a limit under two checkpoints: no pool, no top-up");
    // a layer split: the load holds every stage's part, the serve's checkpoint is the first card's running state alone
    const CheckpointBlocks split_solo = checkpoint_blocks(60 * MiB, {30 * MiB, 30 * MiB}, 100 * MiB, 1, 0, 3);
    const uint64_t first = 30 * MiB + 4108;
    check(checkpoint_topup(split_solo.pinned, first, 100 * MiB, 1, 4, 3) > 0 &&
              checkpoint_topup(split_solo.pinned, 60 * MiB + 4108, 100 * MiB, 1, 4, 3) == 0,
          "a split under a binding limit: the first card's checkpoints fit a pool the stages' sum would not");

    // the experts: 3000 MiB of them, a profile of 1 MiB blobs that covers them all, 2000 MiB of cache room
    PinFacts base;
    base.experts_in_ram = true;
    base.pin = true;
    base.expert_bytes = 3000 * MiB;
    base.cache_room = 2000 * MiB;
    base.profile_blobs.assign(3000, (int64_t) MiB);
    base.ram_known = true;
    base.pinnable = 64 * GiB;
    base.ram_reserve = 2 * GiB;
    check(pinned_after_cache(base).experts == 1000 * MiB, "the experts no cache slot holds");
    PinFacts lend = base;
    lend.prompt_lends = true;
    lend.lend_auto = true;
    check(pinned_after_cache(lend).experts == 2800 * MiB, "an automatic chunk borrows 90% of the slots at most");
    lend.lend_auto = false;
    check(pinned_after_cache(lend).experts == 2872 * MiB, "an explicit chunk borrows all but the slots a loan leaves");
    // the loan takes the cache's last slots: here the profile's colder, larger blobs
    PinFacts heavy = base;
    heavy.expert_bytes = 5000 * MiB;
    heavy.cache_room = 3800 * MiB;
    heavy.profile_blobs.assign(200, (int64_t) MiB);
    heavy.profile_blobs.insert(heavy.profile_blobs.end(), 1800, (int64_t) (2 * MiB));
    heavy.prompt_lends = true;
    heavy.lend_auto = true;
    check(pinned_after_cache(heavy).experts == 1200 * MiB + 3600 * MiB, "a heavy suffix: the borrowed slots' own bytes");
    heavy.lend_auto = false;
    check(pinned_after_cache(heavy).experts == 1200 * MiB + 3672 * MiB, "a heavy suffix, an explicit chunk past 90%");
    PinFacts tail = base;
    tail.kv_tail_bytes = 300 * MiB;
    check(pinned_after_cache(tail).experts == 1300 * MiB, "the elastic KV's tail keeps its experts in RAM without a prompt loan");
    tail.prompt_lends = true;
    tail.lend_auto = true;
    check(pinned_after_cache(tail).experts == 3000 * MiB, "the tail and the loan together, no more than the cache holds");
    PinFacts tiny = base;
    tiny.cache_room = 100 * MiB;
    tiny.prompt_lends = true;
    check(pinned_after_cache(tiny).experts == 2900 * MiB, "a cache under the slots a loan leaves lends none");
    // a short profile of mixed sizes: 2 GiB of experts, which slots of the largest blob would take 5 GiB for
    PinFacts shortp = base;
    shortp.expert_bytes = 17 * GiB;
    shortp.cache_room = 10 * GiB;
    shortp.profile_blobs = {(int64_t) GiB, (int64_t) (GiB / 4), (int64_t) (GiB / 4), (int64_t) (GiB / 4), (int64_t) (GiB / 4)};
    check(pinned_after_cache(shortp).experts == 15 * GiB, "a short profile: only its experts are held, not the slots' room");
    shortp.kv_tail_bytes = 5 * GiB;
    check(pinned_after_cache(shortp).experts == 17 * GiB, "a loan takes back no more than the cache holds");
    PinFacts none = base;
    none.profile_blobs.clear();
    check(pinned_after_cache(none).experts == 3000 * MiB, "no profile: nothing is filled at the start, the whole copy is kept");
    PinFacts ranked = shortp;
    ranked.kv_tail_bytes = 0;
    ranked.cache_room = 3 * GiB;
    ranked.profile_blobs = {(int64_t) GiB, (int64_t) GiB, (int64_t) (2 * GiB), (int64_t) (GiB / 2)};
    check(pinned_after_cache(ranked).experts == 15 * GiB, "the fill stops at the first blob past the room, in profile order");
    PinFacts budget = lend;
    budget.resident_budget = 700 * MiB;
    check(pinned_after_cache(budget).experts == 700 * MiB, "a resident budget bounds the copy");
    PinFacts tight = base;
    tight.pinnable = 3000 * MiB;
    tight.ram_reserve = 1000 * MiB;
    tight.checkpoints = 1500 * MiB;
    const PinBytes tb = pinned_after_cache(tight);
    check(tb.checkpoints == 1500 * MiB && tb.experts == 500 * MiB, "tight RAM: the pool is reserved first, the copy takes the rest");
    PinFacts topup = tight;
    topup.checkpoint_topup = 800 * MiB;
    const PinBytes ub = pinned_after_cache(topup);
    check(ub.checkpoints == 2300 * MiB && ub.experts == 500 * MiB,
          "the slots' top-up is mapped too, but takes only the RAM the copy leaves");
    PinFacts peer = base;
    peer.peer_exclusive = true;
    peer.peer_room = 300 * MiB;
    check(pinned_after_cache(peer).experts == 700 * MiB, "experts only the peer holds have no RAM copy");
    peer.peer_room = 5000 * MiB;
    peer.profile_blobs.assign(2500, (int64_t) MiB);
    check(pinned_after_cache(peer).experts == 500 * MiB, "the peer holds no more than the profile fills it with past the cache");
    peer.peer_exclusive = false;
    check(pinned_after_cache(peer).experts == 1000 * MiB, "without --peer-exclusive the peer's experts keep their RAM copy");
    PinFacts mmap = base;
    mmap.experts_in_ram = false;
    mmap.checkpoints = cp.pinned;
    const PinBytes mb = pinned_after_cache(mmap);
    check(mb.experts == 0 && mb.checkpoints == cp.pinned, "the file mapping locks no experts, the checkpoints still");
    PinFacts unpinned = base;
    unpinned.pin = false;
    check(pinned_after_cache(unpinned).experts == 0, "an unlocked RAM copy maps nothing");
    PinFacts split_mmap = mmap;
    split_mmap.checkpoints = split.pinned;
    check(pinned_after_cache(split_mmap).total() == split.pinned, "a layer split with the file mapping: its whole pool");
    // the loan's count rule, which the prompt path's planner uses too
    check(lend_slots_most(2000, 90) == 1800 && lend_slots_most(2000, 100) == 1872 && lend_slots_most(100, 90) < 0,
          "the loan's count: the share, the slots it leaves");

    std::printf("pin_plan_test: %s\n", failures ? "FAIL" : "OK");
    return failures ? 1 : 0;
}
