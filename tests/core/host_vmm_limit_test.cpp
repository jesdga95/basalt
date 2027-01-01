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
uint64_t limit(std::vector<Card> cards, uint64_t slots, int own = 0) {
    uint64_t got[2];
    for (uint64_t& g : got) {
        MappedVram vram{own, slots};
        for (const Card& c : cards) vram.add(c.device, c.cuda_free, c.nvml_ok, c.nvml_free);
        g = vram.pin_limit();
        cards = {cards.rbegin(), cards.rend()};
    }
    check(got[0] == got[1], "the cards' order does not change the limit");
    return got[0];
}
uint64_t by_nvml(uint64_t free) { return (free - gib(0.5)) * 24; }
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

    // Without NVML on either card the limit is cudaMemGetInfo's least reading, which the slots do not change.
    for (const uint64_t s : {uint64_t(0), slots}) {
        check(limit({{0, gib(0.75), false, 0}}, s) == by_cuda(gib(0.75)), "one card without NVML");
        check(limit({full, {1, gib(4), false, 0}}, s) == by_cuda(gib(0.75)), "a second card without NVML");
        check(limit({{0, gib(4), false, 0}, {1, gib(2), true, gib(1)}}, s) == by_cuda(gib(2)), "a first card without NVML");
        check(limit({{0, gib(0.25), false, 0}, second}, s) == 0, "a card at CUDA's headroom maps none");
    }

    // Post-allocation headroom guard: trigger rollback before VRAM hits zero so staging still fits.
    {
        MappedVram ok{0, 0};
        ok.add(0, gib(0.87), true, gib(1.61));
        ok.add(1, gib(0.90), true, gib(1.80));
        check(ok.has_headroom(), "cards above both CUDA and NVML headroom keep headroom");

        MappedVram low_cuda{0, 0};
        low_cuda.add(0, gib(0.25), true, gib(1.20));
        low_cuda.add(1, gib(2.00), true, gib(2.00));
        check(!low_cuda.has_headroom(), "card at CUDA 256 MiB headroom triggers rollback before query fails");

        MappedVram low_nvml{0, 0};
        low_nvml.add(0, gib(1.00), true, gib(0.50));
        low_nvml.add(1, gib(2.00), true, gib(2.00));
        check(!low_nvml.has_headroom(), "card at NVML 512 MiB headroom triggers rollback");

        low_nvml.add(2, gib(2.00), false, 0);
        check(!low_nvml.has_headroom(), "a missing peer reading must not hide another card at the NVML limit");

        MappedVram no_nvml_ok{0, 0};
        no_nvml_ok.add(0, gib(0.50), false, 0);
        check(no_nvml_ok.has_headroom(), "without NVML, CUDA above 256 MiB keeps headroom");

        MappedVram no_nvml_low{0, 0};
        no_nvml_low.add(0, gib(0.25), false, 0);
        check(!no_nvml_low.has_headroom(), "without NVML, CUDA at 256 MiB triggers rollback");

        // Card holding pre-allocated expert slots starts near the 256 MiB reserve: must stay pinned down to >64 MiB.
        const uint64_t card_slots = gib(18.0);
        for (const uint64_t free_mib : {200ull, 256ull, 300ull}) {
            MappedVram slotted{0, card_slots};
            slotted.add(0, free_mib << 20, true, free_mib << 20);
            slotted.add(1, 1200ull << 20, true, 1200ull << 20);
            check(slotted.pin_limit() > 0 && slotted.has_headroom(),
                  "card with pre-allocated slots keeps headroom near the 256 MiB reserve");
        }
        MappedVram slotted_exhausted{0, card_slots};
        slotted_exhausted.add(0, 64ull << 20, true, 64ull << 20);
        slotted_exhausted.add(1, 1200ull << 20, true, 1200ull << 20);
        check(!slotted_exhausted.has_headroom(), "card with slots triggers rollback when free VRAM hits 64 MiB");

        // Other programs on the card take the process's budget to nothing while the card has room.
        MappedVram no_budget{0, card_slots};
        no_budget.add(0, 0, true, 65ull << 20);
        check(no_budget.has_headroom(), "card with slots is judged by NVML, not by what CUDA leaves the process");
        no_budget.add(1, 1200ull << 20, true, 1200ull << 20);
        check(no_budget.has_headroom(), "a peer card with room leaves that verdict");

        MappedVram no_budget_nvml_less{0, card_slots};
        no_budget_nvml_less.add(0, 0, false, 0);
        check(!no_budget_nvml_less.has_headroom(), "without NVML the card with slots keeps the CUDA floor");

        MappedVram peer_low{0, card_slots};
        peer_low.add(0, 300ull << 20, true, 300ull << 20);
        peer_low.add(1, 256ull << 20, true, 1200ull << 20);
        check(!peer_low.has_headroom(), "non-slot peer card still requires full 256 MiB CUDA headroom");

        MappedVram single_slotted{0, card_slots};
        single_slotted.add(0, 256ull << 20, true, 256ull << 20);
        check(single_slotted.has_headroom(), "single card with slots keeps headroom at 256 MiB free");
    }

    // what the limits together leave: the least of them, none past one
    check(basalt::core::pin_left(gib(20), gib(36), gib(35)) == gib(1), "the tier's limit is nearer than the driver's budget");
    check(basalt::core::pin_left(gib(1), gib(36), gib(20)) == gib(1), "the driver's budget is nearer");
    check(basalt::core::pin_left(gib(20), gib(36), gib(36)) == 0 && basalt::core::pin_left(gib(20), gib(30), gib(36)) == 0, "a limit that is reached");

    // a tier that is in: the OS's budget gives its cushion back, the card's memory and a limit lowered since give nothing
    using basalt::core::settled_pin_limit;
    constexpr uint64_t cushion = basalt::platform::kPinCushion, none = ~uint64_t(0);
    check(settled_pin_limit(gib(43), gib(43), none) == gib(43) + cushion, "the OS's budget set the limit");
    check(settled_pin_limit(gib(43), gib(43), gib(43.25)) == gib(43.25), "the card's memory ends the cushion");
    check(settled_pin_limit(gib(43), gib(43), gib(43)) == gib(43), "both at one figure: no more than the card's memory allows");
    check(settled_pin_limit(gib(40), gib(43), gib(40)) == gib(40), "the card's memory set the limit");
    check(settled_pin_limit(gib(30), gib(43), gib(60)) == gib(30), "a limit lowered after a rollback");
    check(settled_pin_limit(none, none, none) == none && settled_pin_limit(0, 0, 0) == 0, "nothing known, nothing allowed");

    // Auto-derived complement roof bounded by a known host VMM limit (#5029):
    // stays below the VMM cap with margin and granule alignment instead of tripping an all-or-nothing pageable fallback.
    constexpr uint64_t gran = 2ull << 20;
    constexpr uint64_t margin = basalt::core::kPinnedArenaVmmMargin;
    check(pinned_arena_vmm_bound(gib(14.12), 0, gran) == gib(14.12),
          "unbounded VMM limit leaves the auto roof unchanged");
    check(pinned_arena_vmm_bound(gib(14.12), margin, gran) == gib(14.12),
          "exhausted VMM limit at margin falls back to existing roof");
    check(pinned_arena_vmm_bound(gib(14.12), margin + gran - 1, gran) == gib(14.12),
          "VMM limit below margin plus one granule falls back to existing roof");
    {
        const uint64_t vmm_cap = gib(12.11);
        const uint64_t bounded = pinned_arena_vmm_bound(gib(14.12), vmm_cap, gran);
        check(bounded < gib(14.12), "auto roof above VMM cap is shrunk below the cap");
        check(bounded <= vmm_cap - margin, "bounded roof leaves the full VMM margin");
        check(bounded % gran == 0, "bounded roof is aligned to host VMM granularity");
        check(vmm_cap - margin - bounded < gran, "granule rounding loses less than one granule");
    }
    check(pinned_arena_vmm_bound(gib(7.2), gib(12.11), gran) == gib(7.2),
          "auto roof already below VMM cap stays unchanged");
    check(pinned_arena_vmm_bound(gib(28.51), gib(23.72), 0) == gib(23.72) - margin,
          "zero granularity skips alignment while keeping the VMM margin");
    {
        // Tight VMM limit that fits a granule (2 MiB) but no complete eligible expert (4 MiB) must keep the
        // original roof so a strict complement planner preserves its pageable fallback instead of packing 0 experts.
        constexpr uint64_t mib = 1ull << 20;
        const uint64_t room = 128 * mib, min_expert = 4 * mib;
        check(pinned_arena_vmm_bound(room, 65 * mib, gran, min_expert) == room,
              "65 MiB VMM limit (< margin + granule) keeps original roof for pageable fallback");
        const uint64_t b66 = pinned_arena_vmm_bound(room, 66 * mib, gran, min_expert);
        check(b66 == room && ram_tier_pack_bytes(b66, b66, 0, 0) >= min_expert,
              "66 MiB VMM limit (fits 2 MiB granule < 4 MiB expert) keeps original roof so strict planner packs experts");
        const uint64_t b68 = pinned_arena_vmm_bound(room, 68 * mib, gran, min_expert);
        check(b68 == 4 * mib && ram_tier_pack_bytes(b68, b68, 0, 0) == min_expert,
              "68 MiB VMM limit fits one 4 MiB expert and tightens the roof");
        // Variable layer sizes with spares: when avail - spare_bytes > max_spare_blob yet < min_expert, keep room.
        const uint64_t min_large = 6 * mib, spare_bytes = 32 * mib, max_spare = 4 * mib;
        check(pinned_arena_vmm_bound(room, margin + 38 * mib, gran, min_large, spare_bytes, max_spare) == 38 * mib,
              "tightened roof with spares that still leaves room for one eligible expert is accepted");
        // With avail = 37 MiB (gran = 1 MiB): fits = 37 - 32 = 5 MiB > max_spare (4 MiB) but < min_large (6 MiB).
        check(pinned_arena_vmm_bound(room, margin + 37 * mib, mib, min_large, spare_bytes, max_spare) == room,
              "tightened roof whose post-spare pack budget cannot fit any eligible expert keeps original roof");
    }

    // Partial pinning: a registration budget smaller than the span pays for the leading slices; the rest stays pageable.
    {
        const uint64_t b = 5 * gib(1);
        const std::vector<uint64_t> bounds{0, gib(1), 2 * gib(1), 3 * gib(1), 4 * gib(1), 5 * gib(1)};
        check(ram_pin_capped_slices(bounds, b, 4096, b) == 5, "a full budget registers every slice");
        check(ram_pin_capped_slices(bounds, b, 4096, 3 * gib(1)) == 3, "a partial budget registers the slices it pays for");
        check(ram_pin_capped_slices(bounds, b, 4096, 3 * gib(1) + 4096) == 3, "a slice straddling the cap is not registered");
        check(ram_pin_capped_slices(bounds, b, 4096, 0) == 0, "no budget registers nothing");
        check(ram_pin_capped_slices({0, 2 * gib(1), gib(1)}, b, 4096, b) == 1,
              "cuts that are not contiguous stop the registration at the prefix they cover");
        check(ram_pin_capped_slices({0, 4096, 2 * gib(1)}, gib(1), 4096, 2 * gib(1)) == 1, "a cut past the span is not registered");
        check(ram_pin_capped_slices({}, b, 4096, b) == 0 && ram_pin_capped_slices({0, 4096}, b, 0, b) == 0,
              "no cuts or no page size registers nothing");
    }

    std::printf("host_vmm_limit_test: ok (%d checks)\n", checks);
    return 0;
}
