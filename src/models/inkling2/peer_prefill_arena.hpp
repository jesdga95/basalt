// src/models/inkling2/peer_prefill_arena.hpp - the arena decision as pure functions: no CUDA, no InklingModel.
//
// The peer prefill arena holds host copies of the second card's experts in the spill arena's slots once
// at load, so a prompt chunk that runs the main card alone over them reads them from pinned host memory. Two futures:
// without the arena the second card runs the whole run; with it, the price picks how many of the
// run the second card computes (0 to all). The arena is taken when the second card's link is slower
// than the main card's host link and the price's best future is at or below what the forced no-arena
// future costs, divided by one plus the margin. The fill plan and the
// slot tables are the load-time copy and the chunk's maps.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "basalt/prefill/peer_share.hpp"

namespace basalt::models::inkling2 {

/// The arena's margin: the rates are peak-rate estimates, so a marginal win does not justify
/// committing the arena. A named constant, not a knob (C-2).
constexpr double kArenaMargin = 1.0 / 4.0;

/// The arena's answer for one layer: whether the main card runs the layer's second-card experts from
/// the arena (the price's best future is at or below what the forced no-arena future costs, divided
/// by one plus the margin) and
/// how many of them the second card computes instead.
struct ArenaDecision {
    bool arena = false;   ///< the arena holds the layer's second-card experts; the main card runs them
    int take = 0;          ///< how many of them the second card computes
};

/// The per-layer price, from the cards' rates: `link0`/`link1` the main and the second card's host-to-
/// device bytes per second, `rows0`/`rows1` the (token, slot) rows per second each card's products run
/// for this layer's formats. `ram_rows[i]`: the routed rows of the layer's second-card experts, in the order the peer takes them;
/// `main_rows`/`main_bytes`: the rows and bus bytes the main card runs besides them; `peer_rows`: the
/// rows of the second card's own experts; `in_row`/`out_row`: the bytes of one row crossing to the
/// second card and back; `lead`: the main card's head start (0: nothing is priced against it yet);
/// `blob`: the main card's arena reads per held expert.
/// The decision: the arena only pays when the second card's link can be the bottleneck (the
/// crossing crosses it) and the price's best future is at or below what the forced no-arena future costs,
/// divided by one plus the margin - a marginal win does not justify committing it. The peer holds its
/// experts in its own VRAM, so it pays none of `blob`.
inline ArenaDecision arena_taken(double link0, double link1, double rows0, double rows1,
                                  const std::vector<int64_t>& ram_rows, int64_t main_rows,
                                  double main_bytes, int64_t peer_rows, double in_row, double out_row,
                                  double lead, double blob) {
    const prefill::ShareRates r{link0, link1, rows0, rows1, 0.0};
    const prefill::SharePlan plan = prefill::peer_plan(r, ram_rows, main_rows, main_bytes, peer_rows,
                                                       blob, in_row, out_row, lead, 0.0);
    const bool can_bottleneck = link1 < link0;
    const bool arena = can_bottleneck && plan.best_seconds > 0.0 && plan.best_seconds <= plan.none_seconds / (1.0 + kArenaMargin);
    return {arena, plan.take};
}

/// The argument set for one layer's price, built once and shared by the load-time verdict
/// (estimated rows) and the per-chunk take (real rows). The peer holds its experts in its own VRAM,
/// so it stages nothing: `blob` is the main card's arena reads per held expert, and `main_bytes` is
/// the experts neither card holds, whose host reads the main card pays in both futures. The peer's count is
/// `ram_rows.size()` (one row per peer-held expert); `peer_rows` is 0; `lead` is 0 - Inkling has no measured head start, so none is
/// invented.
struct LayerArgs {
    std::vector<int64_t> ram_rows;   ///< the routed rows of the layer's second-card experts, in the order the price takes them
    int64_t main_rows = 0;           ///< the rows of the layer's other experts (pairs - sum(ram_rows))
    double main_bytes = 0;           ///< the experts neither card holds, whose host reads the main card pays in both futures
    int64_t peer_rows = 0;           ///< the second card's own experts are not part of this decision
    double in_row = 0;               ///< one row crossing to the second card: 4 * (n_embd + 2 * n_used)
    double out_row = 0;              ///< one row back: 4 * n_embd
    double lead = 0;                 ///< nothing is priced against a head start yet
    double blob = 0;                 ///< the main card's arena reads per held expert: the expert stride
};

/// The same argument set for the per-chunk take: real rows in, the take out. Same builder, no
/// wiring - the load-time verdict and the per-chunk take share it.
inline ArenaDecision layer_arena(const LayerArgs& a, const prefill::ShareRates& r) {
    return arena_taken(r.link0, r.link1, r.rows0, r.rows1, a.ram_rows, a.main_rows, a.main_bytes,
                        a.peer_rows, a.in_row, a.out_row, a.lead, a.blob);
}

/// The estimated row distribution for the load-time verdict: every expert of the layer looks like
/// it has the same even share of the chunk's routes, at least 1. Routing-free by construction -
/// the chunk's size is a compile-time constant, the per-expert estimate is an estimate, never a
/// measurement.
inline std::vector<int64_t> estimated_expert_rows(int64_t chunk, int n_used, int n_expert) {
    if (n_expert <= 0) return {};
    const int64_t each = std::max<int64_t>(1, chunk * n_used / n_expert);
    return std::vector<int64_t>(n_expert, each);
}

/// The builder. `ram_rows`: the routed rows of the layer's second-card experts, in the order the price takes
/// them (`peer_run_order`, one entry per peer-held expert); `pairs`: the chunk's total (token, expert) rows, so the main card's rows are
/// `pairs - sum(ram_rows)`; `cpu_held`: the layer's CPU-held count - the experts neither card holds, whose host
/// reads the main card pays in both futures, so `main_bytes` is their bytes, never negative; `expert_stride`: an expert's bytes; `n_embd`/`n_used`:
/// the formats one row prices into `in_row`/`out_row`.
inline LayerArgs build_layer_args(const std::vector<int64_t>& ram_rows, int64_t pairs,
                                 int cpu_held, double expert_stride, int n_embd, int n_used) {
    LayerArgs a;
    a.ram_rows = ram_rows;
    int64_t sum = 0;
    for (const int64_t r : ram_rows) sum += r;
    a.main_rows = pairs - sum;
    a.main_bytes = static_cast<double>(std::max(0, cpu_held)) * expert_stride;
    a.peer_rows = 0;
    a.in_row = 4.0 * (static_cast<double>(n_embd) + 2.0 * static_cast<double>(n_used));
    a.out_row = 4.0 * static_cast<double>(n_embd);
    a.lead = 0.0;
    a.blob = expert_stride;
    return a;
}

/// Whether the load-time copy covers one layer: the layout gate's arms and one guard — the verdict took it, the
/// arena is sized for the spill, the layer holds second-card experts, and the layer is not filled yet.
inline bool arena_fill_needed(bool verdict, bool has_spill, bool has_peer_experts, bool already_filled) {
    return verdict && has_spill && has_peer_experts && !already_filled;
}

/// One slot's copy: the arena slot `(slot - keep) * expert_stride`, the second card's slot `j * peer_stride`.
struct FillRow {
    uint64_t dst_offset = 0;   ///< relative to the layer's arena base: the slot in the layer's spill window
    uint64_t src_offset = 0;   ///< relative to the layer's run base on the second card
    uint64_t bytes = 0;        ///< the expert stride: the arena slot's span
};

/// The list of (dst_offset, src_offset, bytes) the load-time copy will use. `hold_slots`: the spill
/// slots of the layer's second-card experts, in expert order; `keep`: the number of slots at the
/// layer's front; `expert_stride`/`peer_stride`: the expert's bytes on the main card and the copy's
/// stride on the second card. Empty when not taken.
inline std::vector<FillRow> fill_plan(bool taken, const std::vector<int32_t>& hold_slots, int keep,
                                      uint64_t expert_stride, uint64_t peer_stride) {
    std::vector<FillRow> out;
    if (!taken || hold_slots.empty()) return out;
    for (uint64_t j = 0; j < hold_slots.size(); ++j) {
        out.push_back({(uint64_t) (hold_slots[(size_t) j] - keep) * expert_stride,
                       j * peer_stride,
                       expert_stride});
    }
    return out;
}

/// The order the second card takes one layer's run of experts: the layer's second-card experts, highest
/// index first, the same order the price reads its rows from (the front) and the tables mark as taken
/// (the first `take`). One order, one function: the choice of which experts the peer gets is made once.
/// `peer_held`: the layer's second-card experts, 1 for each.
inline std::vector<int> peer_run_order(const std::vector<uint8_t>& peer_held) {
    std::vector<int> run;
    for (int e = (int) peer_held.size() - 1; e >= 0; --e)
        if (peer_held[(size_t) e]) run.push_back(e);
    return run;
}
/// The main card's table for a chunk: every expert's slot, the taken run (the first `take` of the layer's
/// second-card experts in the take order) absent. `slot`: the layer's slots; `run`: the layer's second-card
/// experts in the take order; `take`: the price's answer.
inline std::vector<int32_t> main_slots(const std::vector<int32_t>& slot, const std::vector<int>& run, int take) {
    std::vector<int32_t> out(slot.size(), -1);
    for (size_t e = 0; e < slot.size(); ++e) out[e] = slot[e];
    for (size_t j = 0; j < run.size(); ++j)
        if (j < (size_t) take) out[(size_t) run[j]] = -1;
    return out;
}
/// The second card's take-aware map: the taken run (the first `take` of the layer's second-card experts in the
/// take order) to its index in the layer's run, -1 for the rest. The run's blobs lie in expert order on the
/// second card, so a taken expert's index is its position among the held experts in expert order. Same arguments.
/// `n_blobs` is the number of blobs the table numbered: the expert space the caller hands the peer.
struct PeerTable {
    std::vector<int32_t> table;   ///< expert -> its blob index in the layer's run, -1 for the rest
    int n_blobs = 0;              ///< the number of blobs the table numbered
};
inline PeerTable peer_slots(const std::vector<int32_t>& slot, const std::vector<int>& run, int take) {
    std::vector<uint8_t> held(slot.size(), 0);
    for (const int e : run) held[(size_t) e] = 1;
    std::vector<int32_t> out(slot.size(), -1);
    std::vector<int32_t> blob(slot.size(), -1);
    int j = 0;
    for (size_t e = 0; e < slot.size(); ++e)
        if (held[e]) blob[e] = j++;
    for (size_t k = 0; k < run.size(); ++k)
        if (k < (size_t) take) out[(size_t) run[k]] = blob[(size_t) run[k]];
    return {out, j};
}


/// The routing-free staging verdict: whether the main card stages the layer's second-card slots (from the arena,
/// the arena's holding) or only the RAM slots. One predicate, fixed at load, served by both stage sites.
/// `arena`: the load-time verdict; `peer_runs`: whether the second card runs the layer today.
inline bool stage_verdict(bool arena, bool peer_runs) { return arena || !peer_runs; }


/// The staging's want mask over the layer's slots: the slots the chunk's pairs route to, the taken run removed
/// (the caller passes the taken run's -1 table entries through, which removes the taken slots). Kept slots are
/// outside the spill window and are ignored by the staging.
inline std::vector<uint8_t> want_slots(const std::vector<int32_t>& ids, const std::vector<int32_t>& main_table,
                                      int n_expert) {
    std::vector<uint8_t> out((size_t) n_expert, 0);
    for (const int32_t e : ids) {
        if (e < 0 || e >= n_expert) continue;
        const int32_t s = main_table[(size_t) e];
        if (s >= 0 && s < n_expert) out[(size_t) s] = 1;
    }
    return out;
}

}  // namespace basalt::models::inkling2
