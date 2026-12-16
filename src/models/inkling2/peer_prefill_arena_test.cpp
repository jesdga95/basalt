// src/models/inkling2/peer_prefill_arena_test.cpp - the peer prefill arena decision and its fill plan: the
// link-and-margin rule (the second card's link slower than the main card's host link, the arena winning by more than
// the margin), the fill covers exactly the peer-held slots with the dst step the expert stride and the
// src step the peer stride, and the tables mark the taken run absent from the main card and present on
// the peer. All values injected; no model, no CUDA.
#include "models/inkling2/peer_prefill_arena.hpp"

#include <cstdio>
#include <vector>
#include <type_traits>
#include <cstdint>
#include <string>

using namespace basalt::models::inkling2;

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    // --- the verdict: a narrow peer link takes nothing (the arena); a wide one takes some
    // (the two cards' products priced the same; the main card on its own rows)
    const double rows = 4.9e6;  // (token, slot) rows/s at 2.7e11 SMs x clock: one row is three n_embd x n_ff matrices
    const double in_row = 4.0 * (2304.0 + 2.0 * 8.0), out_row = 4.0 * 2304.0;
    const std::vector<int64_t> ram_rows{32, 32, 32, 32};
    const int main_rows = 200;  // the main card's own rows: what prices its row time against the peer's
    const auto narrow = arena_taken(1.6e10, 3.9e9, rows, rows, ram_rows, main_rows, 0.0, 0, in_row, out_row, 0.0, 272.0);  // lead, the expert stride
    expect(narrow.arena, "a narrow peer link takes the arena");
    expect(narrow.take == 0, "the narrow link takes none");
    const auto wide = arena_taken(1.6e10, 1.6e10, rows, rows, ram_rows, main_rows, 0.0, 0, in_row, out_row, 0.0, 272.0);  // lead, the expert stride
    expect(!wide.arena, "a wide peer link takes nothing");
    expect(wide.take > 0, "the wide link takes some: the peer computes them");

    // --- the builder: a fixture layer's numbers, one builder for the load-time verdict and
    // the per-chunk take. The host reads are the CPU-held experts' bytes - the ones the main
    // card reads from host in both futures; the return path is the price's own charging.
    const int fix_n_embd = 2304, fix_n_used = 8;
    const std::vector<int64_t> fix_ram_rows{32, 32, 32, 32};
    const int64_t fix_pairs = 328;   // 128 rows of the second-card experts + 200 of the rest
    const LayerArgs fix = build_layer_args(fix_ram_rows, fix_pairs, 2 /* cpu_held */, 272.0, fix_n_embd, fix_n_used);
    expect(fix.in_row == 4.0 * (fix_n_embd + 2.0 * fix_n_used), "in_row is 4 * (n_embd + 2 * n_used)");
    expect(fix.out_row == 4.0 * fix_n_embd, "out_row is 4 * n_embd");
    expect(fix.main_bytes == 2.0 * 272.0, "main_bytes is the CPU-held experts' host reads: cpu_held * expert_stride");
    expect(fix.peer_rows == 0, "the peer's own experts are not part of this decision");
    expect(fix.blob == 272.0, "blob is the main card's arena reads per expert: the expert stride");
    expect(fix.lead == 0.0, "no measured head start: lead is 0");
    int64_t fix_sum = 0;
    for (const int64_t r : fix.ram_rows) fix_sum += r;
    expect(fix.main_rows + fix_sum == fix_pairs, "main_rows + sum(ram_rows) == pairs");
    const LayerArgs bigger = build_layer_args(fix_ram_rows, fix_pairs, 4 /* cpu_held */, 272.0, fix_n_embd, fix_n_used);
    expect(bigger.main_bytes > fix.main_bytes, "main_bytes grows with the CPU-held count");
    // the price charges the returns: the take rises as the link widens for the same fixture
    const basalt::prefill::ShareRates fix_narrow{1.6e10, 3.9e9, 4.9e6, 4.9e6, 0.0};
    const auto fix_narrow_d = layer_arena(fix, fix_narrow);
    expect(fix_narrow_d.take == 0, "a narrow link1 takes none");
    const basalt::prefill::ShareRates fix_wide{1.6e10, 1.6e10, 4.9e6, 4.9e6, 0.0};
    const auto fix_wide_d = layer_arena(fix, fix_wide);
    expect(fix_wide_d.take > 0, "a wide link1 takes some: the peer computes them");
    expect(fix_wide_d.take < (int) fix.ram_rows.size(), "the wide link1 takes only some of the run");
    const basalt::prefill::ShareRates fix_wider{1.6e10, 2.0e10, 4.9e6, 4.9e6, 0.0};
    const auto fix_wider_d = layer_arena(fix, fix_wider);
    expect(fix_wider_d.take > fix_wide_d.take, "the take rises as the link widens: the returns are priced");
    expect(fix_wider_d.take > 0 && fix_wider_d.take < (int) fix.ram_rows.size(), "an interior take (0 < take < n) for a wider rate");

    // --- the load-time verdict: the link-and-margin rule on the pinned placement.
    // N = 128 peer-held of a 128-expert spill (every spilled expert peer-held), main_bytes = 0,
    // blob = the expert stride, the run is 128 x 256 rows; the main card prices its own rows
    // at the same rate as the peer does on its own experts.
    const double pin_link0 = 6.301e10, pin_link1 = 1.969e9;
    const double pin_rows0 = 4.233e6, pin_rows1 = 1.858e6;
    const std::vector<int64_t> pin_ram_rows(128, 256);
    const LayerArgs pin = build_layer_args(pin_ram_rows, 32768, 0 /* cpu_held */, 4.479e6, 2304, 8);
    expect(pin.blob == 4.479e6, "blob is the expert stride the arena reads at");
    expect(pin.main_bytes == 0.0, "every spilled expert is peer-held: main_bytes is 0, never negative");
    const basalt::prefill::ShareRates pin_rates{pin_link0, pin_link1, pin_rows0, pin_rows1, 0.0};
    const auto pin_decision = layer_arena(pin, pin_rates);
    expect(pin_decision.arena, "the pinned rates take the arena: the crossing is the bottleneck");
    expect(pin_decision.take > 0 && pin_decision.take < (int) pin.ram_rows.size(),
           "an interior take over the pinned rates");
    // The take pins the free-weight second card: charging it for its own VRAM experts (peer_blob = blob)
    // gives 1, not 3. Zero is what makes the second card price only its link's returns.
    expect(pin_decision.take == 3, "the pinned rates take 3: the peer pays its own VRAM experts nothing");
    // the tables carry the take: the sets are disjoint and every id is inside the count its side is told
    {
        const int n_held = 128;
        std::vector<int32_t> pin_slots(n_held);
        for (int e = 0; e < n_held; ++e) pin_slots[(size_t) e] = e;
        const std::vector<uint8_t> pin_held(n_held, 1);
        const std::vector<int> pin_run = peer_run_order(pin_held);
        const auto pin_main = main_slots(pin_slots, pin_run, pin_decision.take);
        const auto pin_peer = peer_slots(pin_slots, pin_run, pin_decision.take);
        expect(pin_peer.n_blobs == n_held, "the peer is told the held run's blob count");
        for (int e = 0; e < n_held; ++e) {
            const bool main_has = pin_main[(size_t) e] >= 0;
            const bool peer_has = pin_peer.table[(size_t) e] >= 0;
            expect(!(main_has && peer_has), "main and peer never hold the same expert");
            expect(main_has || peer_has, "every expert is held by exactly one side");
            if (main_has) expect(pin_main[(size_t) e] < n_held, "the main's slot is inside the layer's expert space");
            if (peer_has) expect(pin_peer.table[(size_t) e] < pin_peer.n_blobs, "the peer's blob index is below the count it reports");
        }
    }

    // --- the link pre-test: a wide link keeps the second card the run
    const basalt::prefill::ShareRates wide_rates{pin_link0, pin_link0, pin_rows0, pin_rows0, 0.0};
    const auto wide_rate_decision = layer_arena(pin, wide_rates);
    expect(!wide_rate_decision.arena, "a wide link is not taken: the crossing is not the bottleneck");

    // --- the margin's two sides: a win under a quarter commits the arena for nothing, a win over it justifies it
    const LayerArgs margin_args{{250, 250, 250, 250}, 0, 1.2e9, 0, 9280, 9216, 0.0, 1.0e6};
    const basalt::prefill::ShareRates margin_rates{1.0e10, 9.0e9, 4.0e6, 1.0e6, 0.0};
    const auto margin_decision = layer_arena(margin_args, margin_rates);
    expect(!margin_decision.arena, "a win under the margin is not taken");
    expect(pin_decision.arena, "the pinned rates' win is over the margin: the arena is taken");
    // --- the price must be priced: a rate the card could not supply must decline, never commit
    const auto pin_rows1_zero = layer_arena(pin, {pin_link0, pin_link1, pin_rows0, 0.0, 0.0});
    expect(!pin_rows1_zero.arena, "rows1 = 0: the price is unpriced, the arena is not taken");
    const auto pin_rows0_zero = layer_arena(pin, {pin_link0, pin_link1, 0.0, pin_rows1, 0.0});
    expect(!pin_rows0_zero.arena, "rows0 = 0: the price is unpriced, the arena is not taken");
    const auto pin_negative = layer_arena(pin, {pin_link0, -pin_link1, pin_rows0, pin_rows1, 0.0});
    expect(!pin_negative.arena, "a negative rate: the price is unpriced, the arena is not taken");

    // --- the CPU-held contract this bug broke: the builder prices the CPU-held count, never the spilled count.
    // A layer where every spilled expert is peer-held: the CPU-held count is 0, main_bytes is 0 honestly.
    const LayerArgs all_held = build_layer_args(std::vector<int64_t>(4, 256), 1024, 0 /* cpu_held */, 272.0, 2304, 8);
    expect(all_held.main_bytes == 0.0, "every spilled expert is peer-held: the CPU-held count is 0");
    // A layer with spilled experts the second card does not hold: main_bytes is that difference x stride.
    const LayerArgs split_held = build_layer_args(std::vector<int64_t>(4, 256), 1024, 6 /* cpu_held */, 272.0, 2304, 8);
    expect(split_held.main_bytes == 6.0 * 272.0, "the spilled experts the second card does not hold price into main_bytes");
    // The clamp is a guard, never the thing that makes a wrong count survivable.
    const LayerArgs negative = build_layer_args(std::vector<int64_t>(4, 256), 1024, -1 /* cpu_held */, 272.0, 2304, 8);
    expect(negative.main_bytes == 0.0, "a negative CPU-held count is refused: the clamp, never negative");

    // --- the fill plan: empty when not taken; taken, one row per peer-held slot, each dst step the
    // expert stride and each src step the peer stride (the two differ: the arena reads them apart)
    const int ne = 32, n_spill = 3, held = 2, keep = ne - n_spill;   // the last three slots are RAM, the peer's two
    const std::vector<int32_t> hold_slots{ne - held, ne - 1};
    expect(fill_plan(false, hold_slots, keep, 272, 512).empty(), "not taken: the fill is empty");
    const std::vector<FillRow> plan = fill_plan(true, hold_slots, keep, 272, 512);
    expect(plan.size() == hold_slots.size(), "one row per peer-held slot");
    expect(plan.size() == 2, "the fill covers exactly the peer-held slots");
    expect(plan[(size_t) 0].dst_offset == (uint64_t) (hold_slots[0] - keep) * 272, "the dst is the slot in the layer's arena");
    expect(plan[(size_t) 1].dst_offset == (uint64_t) (hold_slots[1] - keep) * 272, "the dst is the second slot");
    expect(plan[(size_t) 0].src_offset == 0, "the dst starts at the second card's run base");
    expect(plan[(size_t) 1].src_offset == 512, "the src steps by the peer stride");
    expect(plan[(size_t) 0].bytes == 272, "each row carries the expert stride");
    expect(plan[(size_t) 1].dst_offset - plan[(size_t) 0].dst_offset == 272, "one row per slot: the dst step is the expert stride");
    expect(plan[(size_t) 1].src_offset - plan[(size_t) 0].src_offset == 512, "the src step is the peer stride");
    expect(plan[(size_t) 1].dst_offset - plan[(size_t) 0].dst_offset != plan[(size_t) 1].src_offset - plan[(size_t) 0].src_offset,
           "the two strides differ: a slot is read at the peer stride, not the expert stride");
    // the same arithmetic on non-contiguous slots: the dst steps are the slots' own gaps, the src still steps by the peer stride
    const std::vector<int32_t> gap_slots{ne - 3, ne - 1};   // one RAM slot between the two peer-held ones
    const std::vector<FillRow> gap = fill_plan(true, gap_slots, keep, 272, 512);
    expect(gap.size() == 2, "one row per peer-held slot, still, on a gap");
    expect(gap[(size_t) 0].dst_offset == (uint64_t) (gap_slots[0] - keep) * 272 && gap[(size_t) 1].dst_offset == (uint64_t) (gap_slots[1] - keep) * 272,
           "the dst is the slot in the layer's arena even with a gap");
    expect(gap[(size_t) 0].src_offset == 0 && gap[(size_t) 1].src_offset == 512, "the src steps by the peer stride even with a gap");
    expect(gap[(size_t) 1].dst_offset - gap[(size_t) 0].dst_offset == 2 * 272, "the dst steps by the gap, not by one slot");

    // --- the tables: an interior take (0 < take < the held count), the highest experts taken first
    const int n_expert = 16, n_held = 4, take = 2;
    std::vector<int32_t> slot((size_t) n_expert);
    std::vector<uint8_t> peer_held((size_t) n_expert, 0);
    for (int e = 0; e < n_expert; ++e) {
        slot[(size_t) e] = e;
        if (e >= n_expert - n_held) peer_held[(size_t) e] = 1;
    }
    const std::vector<int> run = peer_run_order(peer_held);
    expect(run == std::vector<int>({15, 14, 13, 12}), "the run is the held experts, highest first");
    const auto main = main_slots(slot, run, take);
    expect(main.size() == (size_t) n_expert, "the main table covers every expert");
    for (int e = 0; e < n_expert; ++e)
        expect(main[(size_t) e] == ((e >= n_expert - 2) ? -1 : e),
               "the taken run is absent from the main table, the rest keeps its slot");
    const auto peer = peer_slots(slot, run, take);
    expect(peer.table.size() == (size_t) n_expert, "the peer table covers every expert");
    for (int e = 0; e < n_expert; ++e) {
        if (e < n_expert - n_held)
            expect(peer.table[(size_t) e] == -1, "the kept experts are absent from the peer table");
        else if (e < n_expert - 2)
            expect(peer.table[(size_t) e] == -1, "the untaken run is absent from the peer table");
        else
            expect(peer.table[(size_t) e] == e - (n_expert - n_held), "the taken run is on the peer, in its expert order");
    }
    // --- the invariant the consumer needs: the table numbers the held run's blobs and every non-absent entry is below the count it reports
    {
        std::string peer_desc;
        for (int e = 0; e < n_expert; ++e)
            if (peer.table[(size_t) e] >= 0)
                peer_desc += "[" + std::to_string(e) + "]=" + std::to_string(peer.table[(size_t) e]) + " ";
        char msg[160];
        std::snprintf(msg, sizeof(msg), "take=%d held=%d: the peer table (%s)", take, n_held, peer_desc.c_str());
        const int expert_space = peer.n_blobs;
        expect(expert_space == n_held, (std::string(msg) + " numbers exactly the held run's blobs").c_str());
        for (int e = 0; e < n_expert; ++e) {
            const int32_t v = peer.table[(size_t) e];
            if (v < 0) continue;
            expect(v < expert_space, (std::string(msg) + " is a blob index below the count the table reports").c_str());
        }
    }

    // --- the extremes: the whole run taken, or none
    const auto all_main = main_slots(slot, run, n_held);
    expect(all_main[(size_t) (n_expert - n_held)] == -1 && all_main[(size_t) (n_expert - 1)] == -1,
           "the whole run taken: the main card runs none of it");
    const auto all_peer = peer_slots(slot, run, n_held);
    expect(all_peer.table[(size_t) (n_expert - n_held)] == 0 && all_peer.table[(size_t) (n_expert - 1)] == n_held - 1,
           "the whole run taken: the peer runs it all, in order");
    const auto empty_main = main_slots(slot, run, 0);
    expect(empty_main[(size_t) (n_expert - n_held)] == n_expert - n_held, "no take: the main card runs the run");
    const auto empty_peer = peer_slots(slot, run, 0);
    for (int e = 0; e < n_expert; ++e)
        expect(empty_peer.table[(size_t) e] == -1, "no take: the peer runs nothing");

    // --- the staging predicate: the routing-free verdict, pinned to its signature so a future
    // edit that adds a routing input breaks the build, and pinned to its truth table so the two sites
    // (the prompt path's stage and the stage-ahead call) can never disagree on a layer
    static_assert(std::is_same_v<decltype(stage_verdict(false, false)), bool>, "stage_verdict returns bool");
    static_assert(std::is_same_v<decltype(&stage_verdict), bool (*)(bool, bool)>,
                  "stage_verdict takes exactly (arena, peer_runs) - no routing input");
    expect(stage_verdict(true, true), "the arena stages the second card's slots: with_peer, whatever the peer runs");
    expect(stage_verdict(true, false), "the arena stages the slots even when the peer does not run");
    expect(!stage_verdict(false, true), "the peer runs: only the RAM slots stage");
    expect(stage_verdict(false, false), "the peer does not run: all slots stage");

    // --- the want mask (a partial take): for an interior take the main table lacks the taken run while the mask
    // still covers the untaken slots (routed ones) so they stage on the main card
    const int w_ne = 10;
    std::vector<int32_t> w_slots(w_ne);
    std::vector<uint8_t> w_peer_held((size_t) w_ne, 0);
    for (int e = 0; e < w_ne; ++e) {
        w_slots[(size_t) e] = e;   // the layout: kept first, then RAM and the peer's run, in slot order
        if (e >= w_ne - 4) w_peer_held[(size_t) e] = 1;
    }
    const auto w_takeout = main_slots(w_slots, peer_run_order(w_peer_held), 2);
    expect(w_takeout[(size_t) 9] == -1 && w_takeout[(size_t) 8] == -1, "the taken run is absent from the main table");
    expect(w_takeout[(size_t) 7] == 7 && w_takeout[(size_t) 6] == 6, "the untaken run keeps its slot");
    const std::vector<int32_t> w_ids{0, 1, 7, 9, 4, 7};   // the chunk's pairs (expert ids)
    const auto w_want = want_slots(w_ids, w_takeout, w_ne);
    expect(w_want.size() == (size_t) w_ne, "the want covers every expert");
    expect(w_want[0] == 1 && w_want[1] == 1 && w_want[4] == 1, "the kept slots stage");
    expect(w_want[7] == 1, "the untaken run stages");
    expect(w_want[9] == 0 && w_want[8] == 0 && w_want[7] == 1 && w_want[6] == 0 && w_want[5] == 0 && w_want[2] == 0 && w_want[3] == 0,
           "the taken run and the unrouted experts are left out");
    // the mask, asserted against the slot indices written out independently
    const std::vector<uint8_t> w_want_want{1, 1, 0, 0, 1, 0, 0, 1, 0, 0};
    expect(w_want == w_want_want, "the want covers exactly the routed experts whose slots stay on the main card");
    // the same fixture with a permuted layout: the mask follows the slot a routed expert sits in, which an expert id is
    // only under an identity layout (the spill numbers slots by rank order, and the second card's run is packed last).
    // Indexing the mask by expert id instead reproduces the identity fixture's mask, so this arm has teeth on it.
    std::vector<int32_t> p_slots(w_ne);
    for (int e = 0; e < w_ne; ++e) p_slots[(size_t) e] = (e + 4) % w_ne;   // the second card's run sits at slots 0..3
    const auto p_takeout = main_slots(p_slots, peer_run_order(w_peer_held), 2);
    expect(p_takeout[(size_t) 8] == -1 && p_takeout[(size_t) 9] == -1, "the permuted layout: the taken run is still absent");
    const auto p_want = want_slots(w_ids, p_takeout, w_ne);
    const std::vector<uint8_t> p_want_want{0, 1, 0, 0, 1, 1, 0, 0, 1, 0};   // slots 1,4,5,8: the routed 7,0,1,4
    expect(p_want == p_want_want, "the want follows the slot each routed expert sits in");
    expect(p_want != w_want_want, "a permuted layout moves the mask: an expert id is not a slot value");
    // the same fixture's tables, both sides, with the index range each side is told
    const auto w_peer = peer_slots(w_slots, peer_run_order(w_peer_held), 2);
    for (int e = 0; e < w_ne; ++e) {
        const bool main_has = w_takeout[(size_t) e] >= 0;
        const bool peer_has = w_peer.table[(size_t) e] >= 0;
        expect(!(main_has && peer_has), "the want fixture: main and peer never hold the same expert");
        expect(main_has || peer_has, "the want fixture: every expert is held by exactly one side");
        if (main_has) expect(w_takeout[(size_t) e] >= 0 && w_takeout[(size_t) e] < w_ne,
                             "the main's slot is inside the layer's expert space");
        if (peer_has) expect(w_peer.table[(size_t) e] >= 0 && w_peer.table[(size_t) e] < w_peer.n_blobs,
                             "the peer's blob index is below the count it reports");
    }

    if (failures == 0) std::printf("peer_prefill_arena_test: ok\n");
    return failures ? 1 : 0;
}
