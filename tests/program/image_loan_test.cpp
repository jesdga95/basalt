// tests/program/image_loan_test.cpp - the room an image encode may borrow, the elastic KV give-back order and the
// elastic KV's ceiling.
#include "basalt/program/image_loan.hpp"
#include "basalt/core/elastic_kv.hpp"

#include <algorithm>
#include <cstdio>

using namespace basalt::program;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

int main() {
    // every expert in RAM: the whole cache is lendable
    {
        const std::vector<int32_t> slot_of = {0, 5, -1, 9};
        CHECK(image_lend_floor(slot_of, {}, 10) == 0);
        CHECK(image_lend_floor(slot_of, {1, 1, 1, 1}, 10) == 0);
    }
    // an expert only in VRAM pins every slot up to its own
    {
        const std::vector<int32_t> slot_of = {0, 5, 7, 9};
        CHECK(image_lend_floor(slot_of, {0, 1, 1, 1}, 10) == 1);
        CHECK(image_lend_floor(slot_of, {1, 0, 1, 1}, 10) == 6);
        CHECK(image_lend_floor(slot_of, {1, 0, 0, 1}, 10) == 8);
        // a slot past the live cache (lent to the KV) does not count
        CHECK(image_lend_floor(slot_of, {1, 1, 1, 0}, 9) == 0);
        // an unplaced expert without a RAM copy does not count either
        CHECK(image_lend_floor({-1, 3}, {0, 1}, 10) == 0);
    }
    // a layer split's encode reads one card's rows alone: the other stages' slot numbers (their own caches) that fall
    // inside this cache's range must not raise its floor, and neither must a row without a RAM copy outside the range
    {
        const std::vector<int32_t> slot_of = {2, 3, 1, 8};   // rows 0-1 main card, rows 2-3 another cache's
        const std::vector<uint8_t> in_ram = {0, 1, 1, 0};
        CHECK(image_lend_floor(slot_of, in_ram, 10) == 9);                       // every row: row 0's slot 2, row 3's 8
        CHECK(image_lend_floor_rows(slot_of, in_ram, 10, 0, 2) == 3);            // main card's rows only
        CHECK(image_lend_floor_rows(slot_of, in_ram, 10, 0, 0) == 0);            // no rows: nothing pins
        // an empty in_ram means every expert has a RAM copy: still nothing pins
        CHECK(image_lend_floor_rows(slot_of, {}, 10, 0, 2) == 0);
        // a range past the table is clamped, never read out of bounds
        CHECK(image_lend_floor_rows(slot_of, in_ram, 10, 0, 99) == 9);
    }
    // lendable room: RAM floor or prompt loan first; file-backed refill opens the whole live cache when no prompt loan
    // covers a tail without RAM copies (e.g. a split's main card keeping its own prompt buffers)
    {
        CHECK(image_lend_room(5000, 5000, -1, false) == 0);
        CHECK(image_lend_room(5000, 5000, -1, true) == 5000);
        CHECK(image_lend_room(5000, 5000, 879, false) == 4121);
        CHECK(image_lend_room(5000, 3000, -1, false) == 2000);
        CHECK(image_lend_room(5000, 3000, 4000, false) == 2000);
        CHECK(image_lend_room(5000, 3000, 1000, false) == 4000);
        CHECK(image_lend_room(0, 0, -1, true) == 0);
        // oversized image (> live): usable capacity still reports all live slots under file_refill
        CHECK(image_lend_room(445, 445, -1, true) == 445);
    }
    // spare KV giveback: skip trimming when the live cache already fits the image and regrowth cannot add RAM-backed
    // tail slots; still trim when the cache is smaller than the image or unplaced RAM experts exist on this card
    {
        const std::vector<int32_t> all_resident = {0, 1, -1, -1};
        const std::vector<uint8_t> no_ram = {0, 0, 0, 0};
        const std::vector<uint8_t> other_card_ram = {0, 0, 1, 1};
        const std::vector<uint8_t> main_card_ram = {0, 1, 0, 0};
        const std::vector<int32_t> unplaced_main = {0, -1, 1, 2};
        // already fits in RAM-backed room: never trim
        CHECK(!image_kv_giveback_needed(100, 5000, 200, unplaced_main, main_card_ram, 0, 2, true));
        // fits live cache, no RAM copies on this card, file_refill on: do not drain spare KV
        CHECK(!image_kv_giveback_needed(665, 5000, 0, all_resident, no_ram, 0, 2, true));
        // unplaced RAM experts only on another split stage: regrowth on main card cannot pull them in
        CHECK(!image_kv_giveback_needed(665, 5000, 0, all_resident, other_card_ram, 0, 2, true));
        // RAM experts on main card are already placed: regrowth cannot add RAM-backed tail slots
        CHECK(!image_kv_giveback_needed(665, 5000, 0, all_resident, main_card_ram, 0, 2, true));
        // unplaced RAM expert on main card: trimming spare KV can regrow RAM-backed tail slots
        CHECK(image_kv_giveback_needed(665, 5000, 0, unplaced_main, main_card_ram, 0, 2, true));
        // image larger than live cache: must trim spare KV to grow the cache even without RAM copies
        CHECK(image_kv_giveback_needed(665, 500, 0, all_resident, no_ram, 0, 2, true));
        // file_refill off and short of RAM room: must trim
        CHECK(image_kv_giveback_needed(665, 5000, 0, all_resident, no_ram, 0, 2, false));
    }
    // idle sessions first, largest spare first; never below keep or the floor; nothing spare is left out
    {
        std::vector<KvHold> h(4);
        h[0] = {20000, 19000, true};    // decoding, 1000 spare
        h[1] = {40000, 8000, false};    // idle, 32000 spare
        h[2] = {4096, 100, false};      // idle at the floor: nothing
        h[3] = {12000, 2000, false};    // idle, 10000 spare
        const auto o = kv_giveback_order(h, 4096);
        CHECK(o.size() == 3);
        if (o.size() == 3) {
            CHECK(o[0].first == 1 && o[0].second == 8000);
            CHECK(o[1].first == 3 && o[1].second == 4096);
            CHECK(o[2].first == 0 && o[2].second == 19000);
        }
    }
    // a session that holds all it backs gives nothing
    {
        std::vector<KvHold> h = {{200000, 200000, false}, {28672, 30000, true}};
        CHECK(kv_giveback_order(h, 4096).empty());
    }
    // the cache's tail in granules, down to the floor: 3 MiB slots over 2 MiB granules, a shrink keeping whole
    // granules (what is left of a slot cut in two is not a slot)
    {
        const int64_t mib = 1 << 20, gran = 2 * mib, mapped = 15 * gran;
        const auto slots_after = [&](int64_t keep) { return (keep + gran - 1) / gran * gran / (3 * mib); };
        CHECK(kv_cache_spare_granules(mapped, gran, 4, slots_after) == 9);    // 4 slots need 12 MiB: 6 granules stay
        CHECK(kv_cache_spare_granules(mapped, gran, 5, slots_after) == 7);    // 15 MiB: 8 granules (16 MiB) stay
        CHECK(kv_cache_spare_granules(mapped, gran, 0, slots_after) == 15);
        CHECK(kv_cache_spare_granules(mapped, gran, 11, slots_after) == 0);   // already below the floor: nothing
        CHECK(kv_cache_spare_granules(0, gran, 0, slots_after) == 0);
    }
    // the elastic tail pays for a grow to the whole context however little VRAM is left above the reserve once
    // everything has loaded: the grow frees from the tail what it adds, and what free VRAM is short of the reserve
    // and the window graphs' headroom (kv_fit's room)
    {
        const int64_t mib = 1 << 20, gran = 2 * mib;
        const auto grow_fits = [&](int64_t kv, int64_t reserve, int64_t headroom, int64_t free_after) {
            const int64_t room = free_after - reserve - headroom;
            return kv - room <= kv_tail_bytes(kv, reserve, headroom, gran);
        };
        // #1359: one 131072-cell int8 session on a 16 GB card, 1.43 GiB unbacked, 509 MiB free under a 700 MiB reserve
        CHECK(grow_fits(1464 * mib, 700 * mib, 0, 509 * mib));
        // two slots with the window graphs' headroom, 108 MiB free under a 1 GiB reserve
        CHECK(grow_fits(11878 * mib, 1024 * mib, 112 * mib, 108 * mib));
        // nothing free at all
        CHECK(grow_fits(1464 * mib, 700 * mib, 112 * mib, 0));
        // whole granules, rounded up: a KV off the granule grid is still paid in full
        CHECK(kv_tail_bytes(3 * mib, 0, 0, gran) == 4 * mib);
        CHECK(kv_tail_bytes(3 * mib, 700 * mib, 112 * mib, gran) % gran == 0);
        // no unbacked cells: no tail
        CHECK(kv_tail_bytes(0, 700 * mib, 112 * mib, gran) == 0);
    }
    // Stable placements share a budget even when the driver reports slightly different room.
    {
        constexpr int64_t mib = 1 << 20, tracked = 10 * 1024 * mib, reserve = 812 * mib, gran = 2 * mib;
        const int64_t budget = kv_startup_budget(603 * mib, tracked);
        CHECK(budget == tracked + 576 * mib);
        CHECK(kv_startup_budget(603 * mib + 1024, tracked) == budget);
        CHECK(kv_startup_budget(608 * mib, tracked) == budget + 32 * mib);
        const auto before = kv_budget_room(budget, tracked, reserve, 603 * mib);
        CHECK(before.planned == -236 * mib && before.usable == before.planned);

        // A 38 MiB KV grow followed by a 280 MiB cache give-back leaves room for a regrow.
        const int64_t now = tracked + 38 * mib - 280 * mib;
        const auto calm = kv_budget_room(budget, now, reserve, reserve + 8 * mib);
        const auto jitter = kv_budget_room(budget, now, reserve, reserve + 9 * mib + 1024);
        CHECK(calm.planned == 6 * mib && calm.usable == calm.planned && jitter.usable == calm.usable);
        const auto cut = [&](int64_t room) { return (38 * mib - room + gran - 1) / gran; };
        CHECK(cut(calm.usable) == cut(jitter.usable));
        // A live room a few dozen MiB below the plan (an untracked transient) still gets the plan's cut.
        const auto shy = kv_budget_room(budget, now, reserve, reserve - 40 * mib);
        const auto shy2 = kv_budget_room(budget, now, reserve, reserve - 40 * mib + 3000);
        CHECK(shy.usable == calm.planned && shy2.usable == shy.usable);
        // Far below the plan the live room wins.
        const auto pressure = kv_budget_room(budget, now, reserve, reserve - 300 * mib);
        CHECK(pressure.planned == calm.planned && pressure.usable == -300 * mib);
        CHECK(cut(pressure.usable) > cut(calm.usable));
        CHECK(kv_budget_room(budget, now, reserve, 0).usable == -reserve);

        const int64_t threshold = reserve + calm.planned - 256 * mib;
        const auto at_threshold = kv_budget_room(budget, now, reserve, threshold);
        const auto past_threshold = kv_budget_room(budget, now, reserve, threshold - 1);
        CHECK(at_threshold.planned == calm.planned && at_threshold.usable == calm.planned);
        CHECK(past_threshold.planned == calm.planned && past_threshold.usable == threshold - 1 - reserve);

        const auto unset = kv_budget_room(std::nullopt, now, reserve, reserve + 8 * mib);
        CHECK(unset.planned == 8 * mib && unset.usable == 8 * mib);
        const auto unset_short = kv_budget_room(std::nullopt, now, reserve, reserve - 1);
        CHECK(unset_short.planned == -1 && unset_short.usable == -1);
    }
    // the ceiling: each session in turn backs what the spare bytes pay for, on the 256-cell grid, up to its context;
    // the bytes are what backing those cells adds
    {
        const auto linear = [](const std::vector<int64_t>& backed) {
            return [backed](size_t i, int64_t cells) { return std::max<int64_t>(cells - backed[i], 0) * 1000; };
        };
        const auto is = [](const KvCeiling& c, int64_t cells, int64_t grow_bytes) {
            return c.cells == cells && c.grow_bytes == grow_bytes;
        };
        // one session at its floor: 100000 more cells' bytes, 99840 on the grid
        std::vector<int64_t> b = {32768}, m = {262144};
        CHECK(is(kv_ceiling(b, m, 100000LL * 1000, linear(b)), 32768 + 99840, 99840LL * 1000));
        CHECK(is(kv_ceiling(b, m, 0, linear(b)), 32768, 0));
        // the cap: below the session's own ceiling it cuts the cells, floored to the grid (100000 -> 99840), and their bytes;
        // -1 is the old result; above, nothing
        CHECK(is(kv_ceiling(b, m, 1LL << 40, linear(b), 100000), 99840, (99840LL - 32768) * 1000));
        // a session that backs more than the cap keeps its cells and adds no bytes
        const std::vector<int64_t> over = {131072};
        CHECK(is(kv_ceiling(over, m, 1LL << 40, linear(over), 100000), 131072, 0));
        CHECK(is(kv_ceiling(b, m, 1LL << 40, linear(b), -1), 262144, (262144LL - 32768) * 1000));
        CHECK(is(kv_ceiling(b, m, 1LL << 40, linear(b), 1LL << 40), 262144, (262144LL - 32768) * 1000));
        CHECK(is(kv_ceiling(b, m, 1LL << 40, linear(b)), 262144, (262144LL - 32768) * 1000));   // the whole context fits
        // a context off the grid is reached whole
        m = {40000};
        CHECK(is(kv_ceiling(b, m, 1LL << 40, linear(b)), 40000, (40000LL - 32768) * 1000));
        // two slots: the first fills to its context, the second takes the rest
        b = {4096, 4096};
        m = {32768, 32768};
        CHECK(is(kv_ceiling(b, m, 40000LL * 1000, linear(b)), 32768 + 4096 + 11264, (28672LL + 11264) * 1000));
        // a session that is not elastic holds its whole context and adds nothing
        b = {-1, 4096};
        CHECK(is(kv_ceiling(b, m, 0, linear(b)), 32768 + 4096, 0));
        // the ceiling as the session's INFO facts say it at READY: the device, the bytes still to back, the cells
        CHECK(basalt::core::elastic_kv_short(99999, 1, 100000));
        CHECK(basalt::core::elastic_kv_short(99999, 4, 400000));
        CHECK(!basalt::core::elastic_kv_short(100000, 4, 400000));
        CHECK(!basalt::core::elastic_kv_short(-1, 1, 100000));
        CHECK(basalt::core::kv_room_word("cuda0", 99840ULL * 1000, 32768 + 99840) == "kv_room=cuda0:99840000:132608");
        CHECK(basalt::core::kv_floor_word("cuda1", 4ULL << 30) == "kv_floor=cuda1:4294967296");
    }
    {   // an encode's slots: a refill that fails leaves everything as it was, however often, and a later one brings them home
        using basalt::program::image_loan_owed;
        using basalt::program::return_loan;
        const std::vector<std::pair<int32_t, int32_t>> out = {{1, 6}, {3, 7}};
        std::vector<std::pair<int32_t, int32_t>> lent = out;
        std::vector<int32_t> slot_of = {0, -1, 2, -1};
        const std::vector<int32_t> off = slot_of;
        int asked = 0;
        for (int k = 0; k < 3; ++k) {
            CHECK(image_loan_owed(false, lent.size(), 0));
            CHECK(!return_loan(lent, slot_of, [&] { ++asked; return false; }));
            CHECK(lent == out && slot_of == off);   // no table entry names a slot whose expert is not back
        }
        // the slots named at the refill are the ones the encode took
        CHECK(return_loan(lent, slot_of, [&] { ++asked; return lent == out && slot_of == off; }));
        CHECK(lent.empty() && slot_of == std::vector<int32_t>({0, 6, 2, 7}));
        CHECK(!image_loan_owed(false, lent.size(), 0));
        CHECK(return_loan(lent, slot_of, [&] { ++asked; return false; }));   // nothing lent: nothing is copied
        CHECK(asked == 4);
        CHECK(!image_loan_owed(true, 2, 0));       // an encode is using them
        CHECK(!image_loan_owed(false, 2, 1024));   // a prompt read took them over: its buffers lie there
    }
    {   // the cleanup after an image command, as vis_detach does it: only an encode's slots go back
        using basalt::program::image_loan_owed;
        using basalt::program::prompt_loan_out;
        const std::vector<std::pair<int32_t, int32_t>> out = {{1, 6}, {3, 7}};
        std::vector<std::pair<int32_t, int32_t>> lent;
        std::vector<int32_t> slot_of;
        int32_t first_now = 0;
        int asked = 0;
        const auto cleanup = [&](int64_t chunk, bool copies) {
            if (prompt_loan_out(lent.size(), chunk)) return true;
            first_now = -1;
            return !image_loan_owed(false, lent.size(), chunk) ||
                   basalt::program::return_loan(lent, slot_of, [&] { ++asked; return copies; });
        };
        const auto lend = [&] { lent = out; slot_of = {0, -1, 2, -1}; first_now = 6; asked = 0; };
        for (const bool copies : {true, false}) {   // a refused attach: the loan is a prompt read's, and stays it
            lend();
            CHECK(cleanup(1024, copies) && cleanup(1024, copies));
            CHECK(asked == 0 && lent == out && slot_of == std::vector<int32_t>({0, -1, 2, -1}) && first_now == 6);
        }
        lend();   // an encoder that could not be placed: nothing is attached, and its slots go back all the same
        CHECK(!cleanup(0, false) && lent == out && first_now == -1);
        CHECK(cleanup(0, true) && lent.empty() && slot_of == std::vector<int32_t>({0, 6, 2, 7}));
        CHECK(asked == 2);
        CHECK(cleanup(0, false) && cleanup(1024, false) && asked == 2);   // nothing lent: nothing is copied
    }
    {   // images alone after a prompt read whose own return failed: each one tries the return again before it borrows
        using basalt::program::image_loan_owed;
        using basalt::program::prompt_loan_out;
        using basalt::program::prompt_loan_owed;
        using basalt::program::return_loan;
        const std::vector<std::pair<int32_t, int32_t>> out = {{1, 6}, {3, 7}};
        const std::vector<int32_t> off = {0, -1, 2, -1}, home = {0, 6, 2, 7};
        std::vector<std::pair<int32_t, int32_t>> lent = out;
        std::vector<int32_t> slot_of = off;
        int64_t chunk = 1024;
        int queued = 0, synced = 0;
        bool copies = true, sync = true;
        const auto give_back = [&] {
            return return_loan(lent, slot_of, [&] { ++queued; return copies && (++synced, sync); });
        };
        const auto attach = [&](bool read_open) {   // vis_attach's order
            if (prompt_loan_owed(read_open, lent.size(), chunk)) {
                if (!give_back()) return false;
                chunk = 0;
            }
            if (!lent.empty()) return false;
            chunk = 0;
            lent = out;
            slot_of = off;
            return true;
        };
        const auto cleanup = [&] {   // vis_detach's
            if (prompt_loan_out(lent.size(), chunk)) return true;
            return !image_loan_owed(false, lent.size(), chunk) || give_back();
        };
        const auto kept = [&] { return lent == out && slot_of == off && chunk == 1024; };
        CHECK(!attach(true) && cleanup() && kept() && queued == 0);   // the read is open: its buffers lie there
        copies = false;
        for (int k = 1; k <= 2; ++k) CHECK(!attach(false) && cleanup() && kept() && queued == k && synced == 0);
        copies = true;
        sync = false;
        for (int k = 1; k <= 2; ++k) CHECK(!attach(false) && cleanup() && kept() && queued == 2 + k && synced == k);
        sync = true;
        CHECK(attach(false) && lent == out && chunk == 0 && queued == 5);   // home, and borrowed by the image
        CHECK(cleanup() && lent.empty() && slot_of == home && queued == 6);
        CHECK(attach(false) && queued == 6 && cleanup() && slot_of == home);   // the next image finds nothing owed
    }
    if (g_fail == 0) std::printf("image_loan_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
