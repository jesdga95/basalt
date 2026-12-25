// tests/core/host_vmm_limit_test.cpp - the host VMM that WDDM is asked to keep mapped, from the free VRAM of every card a span
// is mapped into (CPU only: the arithmetic, no GPU).
#include "basalt/core/ram_load.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace basalt::core;
namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
uint64_t gib(double g) { return (uint64_t) (g * 1073741824.0); }

struct Card { int device; uint64_t cuda_free; bool nvml_ok; uint64_t nvml_free; };

/// The limit over `cards`, in either order, for a tier with `slots` bytes of expert slots on card `own`.
uint64_t limit(std::vector<Card> cards, uint64_t slots, int own = 0, bool shared = true) {
    uint64_t got[2];
    for (uint64_t& g : got) {
        MappedVram vram{own, slots};
        for (const Card& c : cards) vram.add(c.device, c.cuda_free, c.nvml_ok, c.nvml_free);
        g = vram.pin_limit(shared);
        cards = {cards.rbegin(), cards.rend()};
    }
    check(got[0] == got[1], "the cards' order does not change the limit");
    return got[0];
}
uint64_t by_nvml(uint64_t free, uint64_t ratio = 24) { return (free - gib(0.5)) * ratio; }
uint64_t by_cuda(uint64_t free) { return (free - gib(0.25)) * 64; }
}

int run_host_vmm_limit_test() {
    const uint64_t slots = gib(20);

    // One card whose slots fill it: they count as free, and without slots its reading stands as it is.
    const Card full{0, gib(0.75), true, gib(1)};
    check(limit({full}, slots) == by_nvml(gib(21)), "the tier's own slots count as free");
    check(limit({full}, 0) == by_nvml(gib(1)), "without slots NVML's reading stands");
    check(limit({{0, gib(1), true, gib(0.5)}}, 0) == 0, "a card at the headroom maps none");

    // A second card with less free than the first has with its slots sets the limit, and is not given those slots.
    const Card second{1, gib(4), true, gib(3)};
    check(limit({full, second}, slots) == by_nvml(gib(3)), "a second card with less room sets the limit");
    check(limit({full, {1, gib(4), true, gib(0.5)}}, slots) == 0, "a full second card maps none, whatever the first one's slots");
    check(limit({full, {1, gib(30), true, gib(30)}}, slots) == by_nvml(gib(21)), "a second card with more room leaves the first one's limit");
    check(limit({full, second}, 0) == by_nvml(gib(1)), "without slots the least reading of the two stands");
    check(limit({full, second}, slots, 1) == by_nvml(gib(1)), "slots on the second card leave the first one's reading as it is");

    // One card's own mapping is not capped as a peer mapping is: it holds 256 times the free VRAM above headroom.
    check(limit({full}, slots, 0, false) == by_nvml(gib(21), 256), "a single mapping reads a card at 256x");
    check(limit({{0, gib(1), true, gib(0.5)}}, 0, 0, false) == 0, "a card at the headroom maps none alone");
    check(limit({{0, gib(0.75), false, 0}}, 0, 0, false) == by_cuda(gib(0.75)), "a single mapping without NVML");

    // Without NVML on either card the limit is cudaMemGetInfo's least reading, which the slots do not change.
    for (const uint64_t s : {uint64_t(0), slots}) {
        check(limit({{0, gib(0.75), false, 0}}, s) == by_cuda(gib(0.75)), "one card without NVML");
        check(limit({full, {1, gib(4), false, 0}}, s) == by_cuda(gib(0.75)), "a second card without NVML");
        check(limit({{0, gib(4), false, 0}, {1, gib(2), true, gib(1)}}, s) == by_cuda(gib(2)), "a first card without NVML");
        check(limit({{0, gib(0.25), false, 0}, second}, s) == 0, "a card at CUDA's headroom maps none");
    }

    std::printf("host_vmm_limit_test: ok (%d checks)\n", checks);
    return 0;
}
