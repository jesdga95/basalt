// tests/models/qwen4exp/pin_plan_test.cpp - the host bytes a server locks after the expert cache is sized, which the
// cache's estimate charges: the RAM copy of the experts under each residency mode and RAM bound, and the checkpoint pool
// under its limit, the chains' demand and the RAM (host only).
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
    PinInputs base;
    base.experts_in_ram = true;
    base.pin = true;
    base.expert_bytes = 17 * GiB;
    base.cache_bytes = 10 * GiB;
    base.ram_cap = 64 * GiB;

    check(pinned_expert_bytes(base) == 7 * GiB, "the experts no cache slot holds");
    PinInputs lend = base;
    lend.lend_pct = kMaxLendPct;
    check(pinned_expert_bytes(lend) == 7 * GiB + 10 * GiB * 90 / 100, "plus those of the slots the prompt path borrows");
    lend.lend_pct = 100;
    check(pinned_expert_bytes(lend) == 17 * GiB, "every slot lent: every expert");
    PinInputs budget = lend;
    budget.lend_pct = kMaxLendPct;
    budget.ram_cap = 2 * GiB;
    check(pinned_expert_bytes(budget) == 2 * GiB, "a resident budget bounds the copy");
    PinInputs peer = base;
    peer.peer_bytes = 3 * GiB;
    check(pinned_expert_bytes(peer) == 4 * GiB, "experts only the peer holds have no RAM copy");
    peer.peer_bytes = 20 * GiB;
    check(pinned_expert_bytes(peer) == 0, "a peer holding the rest leaves no copy");
    PinInputs mmap = base;
    mmap.experts_in_ram = false;
    check(pinned_expert_bytes(mmap) == 0, "experts read through the file mapping lock nothing");
    PinInputs unpinned = base;
    unpinned.pin = false;
    check(pinned_expert_bytes(unpinned) == 0, "an unlocked RAM copy maps nothing");

    // the checkpoint pool: one checkpoint of 63 MiB, the solo chain and one batch slot
    PinInputs cp;
    cp.checkpoint_bytes = 63 * MiB;
    cp.prompt_cache = 1;
    cp.slots = 1;
    cp.pool_limit = 4096 * MiB;
    const uint64_t demand = 63 * MiB * (basalt::program::conv_cache::pool_most(1, 1) + 1);
    check(pinned_checkpoint_bytes(cp) == demand, "the chains' demand and the save's block, under a larger limit");
    PinInputs big = cp;
    big.pool_limit = 1ull << 40;
    check(pinned_checkpoint_bytes(big) == pinned_checkpoint_bytes(cp), "a larger limit the chains cannot fill changes nothing");
    PinInputs many = cp;
    many.prompt_cache = 64;
    many.slots = 64;
    check(pinned_checkpoint_bytes(many) == 63 * MiB * (4096 / 63), "a binding limit: what it fits, the save's block within it");
    PinInputs ram = many;
    ram.checkpoint_ram = 10 * 63 * MiB;
    check(pinned_checkpoint_bytes(ram) == 63 * MiB * 10, "the RAM there is bounds the pool");
    ram.checkpoint_ram = 2 * 63 * MiB;
    check(pinned_checkpoint_bytes(ram) == 0, "a pool the RAM holds fewer than two of is off");
    PinInputs off = cp;
    off.prompt_cache = 0;
    check(pinned_checkpoint_bytes(off) == 0, "checkpoints off");
    PinInputs mmap_cp = cp;
    mmap_cp.experts_in_ram = false;
    check(pinned_expert_bytes(mmap_cp) == 0 && pinned_checkpoint_bytes(mmap_cp) == demand,
          "checkpoints are locked whether or not the experts are");

    std::printf("pin_plan_test: %s\n", failures ? "FAIL" : "OK");
    return failures ? 1 : 0;
}
