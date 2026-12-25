// tests/core/resident_pack_room_test.cpp - how many experts of the complement a RAM copy may pack when the adaptive
// swaps' free places have to live beside them (CPU only: the sizing arithmetic, no GPU, no file, no model).
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/ram_load.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>


using namespace basalt::core;
namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
uint64_t gib(double g) { return (uint64_t) (g * 1073741824.0); }
uint64_t mib(double m) { return (uint64_t) (m * 1048576.0); }

// A single Blackwell card's numbers: a RAM room of 41.8 GiB for the experts the expert cache does not hold, and
// 0.45 GiB of free places, no place bigger than 2.3 MiB.
const uint64_t kRoom = gib(41.8), kSpares = gib(0.45), kPlace = mib(2.3);

/// The room the pack leaves beside what it packs.
uint64_t beside(uint64_t packed) { return kRoom - packed; }
}

int run_resident_pack_room_test() {
    using basalt::platform::kBoundHostRegistration;
    using basalt::platform::kRamHardFloor;
    if constexpr (kBoundHostRegistration) {
        check(top_up_reserve(gib(2)) == plan_reserve(gib(2)) + gib(2) + kRamHardFloor,
              "a Windows top-up leaves the plan's reserve, the guard's line again and the load-check floor");
        check(top_up_reserve(0) == kRamHardFloor, "a guard that is off still leaves the load-check floor");
        check(top_up_reserve(UINT64_MAX / 2) == UINT64_MAX &&
              ram_tier_room(gib(55), top_up_reserve(UINT64_MAX / 2), false) == 0,
              "a large top-up reserve cannot wrap around and admit RAM");
    } else {
        check(top_up_reserve(gib(2)) == plan_reserve(gib(2)), "off Windows the top-up keeps the plan's reserve");
        check(top_up_reserve(0) == 0, "off Windows a guard that is off leaves nothing");
    }

    // A budget with the places' size beside it keeps every expert it was given: the places come out of the RAM room,
    // never out of the budget, so the copy does not lose an expert the user asked for.
    check(ram_tier_pack_bytes(gib(39), kRoom, kSpares, kPlace) == gib(39), "a budget below the places keeps its experts whole");
    check(ram_tier_pack_bytes(kRoom - kSpares, kRoom, kSpares, kPlace) == kRoom - kSpares,
          "a budget exactly at the places' edge keeps its experts whole");

    // A budget inside the places' own size of the room gives way to them: without a place an evicted expert is not
    // evicted at all, so the tier moves nothing, which costs far more than the coldest experts.
    check(ram_tier_pack_bytes(gib(41.6), kRoom, kSpares, kPlace) == kRoom - kSpares,
          "a budget inside the places' size funds the places instead");
    check(beside(ram_tier_pack_bytes(gib(41.6), kRoom, kSpares, kPlace)) == kSpares,
          "giving way leaves the places whole beside the pack");

    // The automatic sizing: the budget is the room itself, so it always lands in the places' band. This is the case
    // that silently froze the tier, because the pack reached the last byte of the room and the places were dropped.
    check(ram_tier_pack_bytes(kRoom, kRoom, kSpares, kPlace) == kRoom - kSpares, "a budget equal to the room funds the places");
    check(ram_tier_pack_bytes(std::numeric_limits<uint64_t>::max(), kRoom, kSpares, kPlace) == kRoom - kSpares,
          "a budget above the room is the room's, not the caller's");

    // What every arm above has in common: the places are left whole beside the pack, and the pack passes neither the
    // budget nor the room. A budget below the places' edge is the binding one, so it keeps its own figure exactly.
    for (const uint64_t budget : {gib(1), gib(20), gib(39), gib(41.6), kRoom, std::numeric_limits<uint64_t>::max()}) {
        const uint64_t packed = ram_tier_pack_bytes(budget, kRoom, kSpares, kPlace);
        check(packed <= budget && packed <= kRoom - kSpares, "the pack passes neither the budget nor the room less places");
        check(beside(packed) >= kSpares, "the places stay whole beside the pack");
    }
    check(beside(ram_tier_pack_bytes(gib(20), kRoom, kSpares, kPlace)) > kSpares, "a budget below the places keeps their room");
    // The room's own slack over the places is one place at most, or the pack would not have given way: the guard that
    // decides whether the places can exist at all is that slack, not a reserve taken out of the pack.
    check(kRoom - kSpares > kPlace, "the room holds the places and more than one place beside them");

    // No places, or a room that cannot hold them: nothing is given up for places that cannot exist, and the caller
    // clears them and says so. The room alone filling with them is the same case for a second reading.
    check(ram_tier_pack_bytes(gib(39), kRoom, 0, kPlace) == gib(39), "no places asked for packs to the budget");
    check(ram_tier_pack_bytes(gib(39), gib(0.4), kSpares, kPlace) == gib(39), "a room below the places gives up nothing");
    check(ram_tier_pack_bytes(gib(39), kSpares, kSpares, kPlace) == gib(39), "a room equal to the places gives up nothing");
    check(ram_tier_pack_bytes(gib(39), kSpares + kPlace, kSpares, kPlace) == gib(39),
          "a room of the places alone gives up nothing");
    check(ram_tier_pack_bytes(0, kRoom, kSpares, kPlace) == 0, "a zero budget packs nothing");
    check(ram_tier_pack_bytes(gib(39), kRoom, kSpares, 0) == gib(39), "an unnamed place size is still a pack with places");
    check(ram_tier_pack_bytes(kRoom, kRoom, kSpares, 0) == kRoom - kSpares, "an unnamed place size still funds the places");
    check(ram_tier_pack_bytes(kRoom, kRoom, kSpares, gib(41.5)) == kRoom,
          "places that fill the room leave the pack as it was");

    // The room the places may fill is the tier's room, driver tracking included: a pinned tier's room is below the
    // free RAM it was read from, and the pack follows it down rather than the reading.
    const uint64_t avail = gib(51), reserve = gib(9);
    const uint64_t room = ram_tier_room(avail, reserve, true);
    check(room < ram_tier_room(avail, reserve, false), "a pinned room is below a pageable one");
    check(ram_tier_pack_bytes(room, room, kSpares, kPlace) == room - kSpares, "the pack is bound by the pinned room");
    check(ram_tier_room(avail, reserve, true) - ram_tier_pack_bytes(room, room, kSpares, kPlace) == kSpares,
          "the pinned room leaves the places beside the pack");

    // HostMemory-aware ram_tier_room and file_cache_keep under a cgroup limit vs no-cgroup parity.
    {
        basalt::platform::HostMemory cg;
        cg.host_available = cg.host_pinnable = gib(115);
        cg.cgroup_available = cg.cgroup_limit = gib(71.5);
        cg.available = cg.pinnable = gib(71.5);
        const uint64_t host_res = gib(32), extra = kPostPlanHostBytes;
        check(ram_tier_room(cg, host_res, true, extra) == ram_tier_room(gib(69.5), extra, true),
              "cgroup HostMemory ram_tier_room (pinned) uses cgroup_ram_reserve plus extra");
        check(ram_tier_room(cg, host_res, false, extra) == ram_tier_room(gib(69.5), extra, false),
              "cgroup HostMemory ram_tier_room (pageable) uses cgroup_ram_reserve plus extra");
        const FileCache fc{gib(2), 0};
        const uint64_t usable = basalt::platform::ram_usable(cg, host_res, true);
        check(file_cache_keep(usable, extra, true, gib(60), fc) == 0,
              "60 GiB complement fits in 71.5 GiB cgroup with 32 GiB host reserve and zero file-cache keep");
        basalt::platform::HostMemory tight = cg;
        tight.host_available = tight.host_pinnable = tight.available = tight.pinnable = gib(40);
        check(file_cache_keep(basalt::platform::ram_usable(tight, host_res, true), extra, true, gib(60), fc) > 0,
              "tight host RAM still spills and keeps file-cache headroom");
        basalt::platform::HostMemory nocg;
        nocg.host_available = nocg.host_pinnable = nocg.available = nocg.pinnable = gib(100);
        check(ram_tier_room(nocg, host_res, true, extra) == ram_tier_room(gib(100), host_res + extra, true) &&
                  ram_tier_room(nocg, host_res, false, extra) == ram_tier_room(gib(100), host_res + extra, false),
              "no-cgroup HostMemory overload matches scalar ram_tier_room");
    }

    // open_sized() reserves kReadPast past the last slot; sized_slots_within must exclude any slot whose end
    // leaves fewer than kReadPast mapped bytes (including a segment-aligned slot end).
    {
        constexpr uint64_t kSlot = 262144;   // 256 KiB: 8 slots == exact 2 MiB segment
        constexpr int64_t kSlots = 32;       // 8 MiB total
        constexpr uint64_t kPad = ExpertCache::kReadPast;
        std::vector<uint64_t> off((size_t) kSlots + 1, 0);
        for (int64_t i = 0; i < kSlots; ++i) off[(size_t) i + 1] = off[(size_t) i] + kSlot;
        check(ExpertCache::sized_slots_within(off, 0) == 0, "sized_slots_within(0) == 0");
        check(ExpertCache::sized_slots_within(off, (int64_t) kPad) == 0, "sized_slots_within(kReadPast) == 0");
        check(ExpertCache::sized_slots_within(off, (int64_t) kSlot) == 0, "exact first slot end without kReadPast is excluded");
        check(ExpertCache::sized_slots_within(off, (int64_t) (kSlot + kPad - 1)) == 0, "one byte short of kReadPast is excluded");
        check(ExpertCache::sized_slots_within(off, (int64_t) (kSlot + kPad)) == 1, "first slot with kReadPast fits");
        check(ExpertCache::sized_slots_within(off, (int64_t) (8 * kSlot)) == 7, "segment-aligned 2 MiB boundary excludes slot 7");
        check(ExpertCache::sized_slots_within(off, (int64_t) (24 * kSlot)) == 23, "segment-aligned 6 MiB boundary excludes slot 23");
        check(ExpertCache::sized_slots_within(off, (int64_t) (32 * kSlot)) == 31, "exact full_bytes without kReadPast excludes last slot");
        check(ExpertCache::sized_slots_within(off, (int64_t) (32 * kSlot + kPad - 1)) == 31, "full_bytes + kReadPast - 1 excludes last slot");
        check(ExpertCache::sized_slots_within(off, (int64_t) (32 * kSlot + kPad)) == 32, "full_bytes + kReadPast keeps all slots");
        check(ExpertCache::sized_slots_within(off, (int64_t) (40 * kSlot)) == 32, "full mapped range with trailing granule keeps all slots");
    }

    std::printf("resident_pack_room_test: %d checks\n", checks);
    return 0;
}
