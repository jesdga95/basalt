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
    const uint64_t demand_blocks = basalt::program::conv_cache::pool_most(1, 1) + 1;
    const CheckpointBlocks cp = checkpoint_blocks(63 * MiB, {63 * MiB}, 4096 * MiB, 1, 1);
    check(cp.keep == demand_blocks && cp.pinned == 63 * MiB * demand_blocks,
          "the chains' demand and the save's block, under a larger limit");
    const CheckpointBlocks big = checkpoint_blocks(63 * MiB, {63 * MiB}, 1ull << 40, 1, 1);
    check(big.pinned == cp.pinned, "a larger limit the chains cannot fill changes nothing");
    const CheckpointBlocks bind = checkpoint_blocks(63 * MiB, {63 * MiB}, 4096 * MiB, 64, 64);
    check(bind.pool == 4096 / 63 - 1 && bind.pinned == 63 * MiB * (4096 / 63), "a binding limit: what it fits, the save's block in it");
    const CheckpointBlocks split = checkpoint_blocks(90 * MiB, {60 * MiB, 30 * MiB}, 4096 * MiB, 1, 1);
    check(split.pinned == 90 * MiB * demand_blocks, "a layer split: every stage's part, as many blocks of each");
    const CheckpointBlocks small = checkpoint_blocks(63 * MiB, {0}, 4096 * MiB, 1, 1);
    check(small.pool > 0 && small.pinned == 0, "a part too small to pool is not locked");
    check(checkpoint_blocks(63 * MiB, {63 * MiB}, 100 * MiB, 1, 1).pool == 0, "a limit under two checkpoints: no pool");
    check(checkpoint_blocks(63 * MiB, {63 * MiB}, 4096 * MiB, 0, 1).pinned == 0, "checkpoints off");

    PinFacts base;
    base.experts_in_ram = true;
    base.pin = true;
    base.expert_bytes = 17 * GiB;
    base.cache_room = 10 * GiB;
    base.ram_known = true;
    base.pinnable = 64 * GiB;
    base.ram_reserve = 2 * GiB;
    check(pinned_after_cache(base).experts == 7 * GiB, "the experts no cache slot holds");
    PinFacts lend = base;
    lend.prompt_lends = true;
    check(pinned_after_cache(lend).experts == 7 * GiB + 10 * GiB * 90 / 100, "plus those of the slots the prompt path borrows");
    PinFacts tail = base;
    tail.kv_tail_bytes = 3 * GiB;
    check(pinned_after_cache(tail).experts == 10 * GiB, "the elastic KV's tail keeps its experts in RAM without a prompt loan");
    tail.prompt_lends = true;
    check(pinned_after_cache(tail).experts == 17 * GiB, "the tail and the loan together, no more than the cache");
    PinFacts prof = base;
    prof.profile_slots_bytes = 4 * GiB;
    check(pinned_after_cache(prof).experts == 13 * GiB, "a short profile fills fewer slots than there is room for");
    PinFacts budget = lend;
    budget.resident_budget = 2 * GiB;
    check(pinned_after_cache(budget).experts == 2 * GiB, "a resident budget bounds the copy");
    PinFacts tight = base;
    tight.pinnable = 9 * GiB;
    tight.checkpoints = 4 * GiB;
    const PinBytes tb = pinned_after_cache(tight);
    check(tb.checkpoints == 4 * GiB && tb.experts == 3 * GiB, "tight RAM: the pool is reserved first, the copy takes the rest");
    PinFacts peer = base;
    peer.peer_exclusive = true;
    peer.peer_room = 3 * GiB;
    check(pinned_after_cache(peer).experts == 4 * GiB, "experts only the peer holds have no RAM copy");
    peer.peer_room = 20 * GiB;
    peer.profile_bytes = 12 * GiB;
    check(pinned_after_cache(peer).experts == 5 * GiB, "the peer holds no more than the profile fills it with");
    peer.peer_exclusive = false;
    check(pinned_after_cache(peer).experts == 7 * GiB, "without --peer-exclusive the peer's experts keep their RAM copy");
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

    std::printf("pin_plan_test: %s\n", failures ? "FAIL" : "OK");
    return failures ? 1 : 0;
}
