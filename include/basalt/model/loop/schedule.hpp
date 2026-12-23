// include/basalt/model/loop/schedule.hpp - a looped adapter's configuration and visit schedule, shared by every model
// (host only, no device).
//
// A loop adapter is a small trained overlay on a frozen base model.  The layers [0, n_layers) split into a prelude
// [0, core_lb), a core [core_lb, core_le) and a coda [core_le, n_layers); the core runs T passes per token:
//
//   pass 0:     every layer up to core_le - 1; R entering core_lb is kept as ANCHOR, R after core_le - 1 as M
//   pass p>=1:  the core again; before its first visit R = ENTRY_p(ANCHOR, M), before visit i R = MIXER_{p,i}(R, M) on
//               the mixer layers, each visit with pass p's LoRAs; M stays pass p-1's output for the whole pass and
//               becomes this pass's output after its last visit
//   coda:       layers core_le .. n_layers - 1 once; the first `coda` of them carry the coda LoRAs
//
// An extra visit reuses its layer's weights and experts and owns its own recurrent and attention state: a model maps
// (layer, ordinal) to that state.  The per-pass gates read row slot(p-1) of every `*_pass` table and slot(T-1-p) of
// every `*_rem` table, slot(i) = clamp(i, 0, min(n_slots - 1, max_slot)).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::model::loop {

struct Config {
    int passes = 0;                     ///< T, the effective pass count; below 2 the adapter adds nothing
    int max_trained = 0;                ///< the checkpoint's max_trained_passes
    int64_t n_layers = 0;
    int64_t core_lb = 0, core_le = 0;   ///< the looped layers [core_lb, core_le)
    int64_t coda = 0;                   ///< layers after the core with coda LoRAs
    int n_slots = 0;                    ///< rows of every *_pass / *_rem table
    int max_slot = -1;                  ///< the slot cap (-1: none beyond n_slots)
    std::vector<int64_t> mixer_layers;  ///< physical core layers with a cross-pass mixer, increasing
    /// Adaptive gear (opt-in; both false leaves the fixed-pass loop byte-identical).  `adaptive` picks each token's
    /// pass count from its two Hyper-Connection syndromes; `cache_1x` keeps only the pass-0 state slots and
    /// snapshots/restores them around the extra passes.
    bool adaptive = false;
    bool cache_1x = false;
    float tau_p1 = 2.536153f;           ///< the syndrome threshold for one pass
    float tau_p2 = 2.607781f;           ///< the syndrome threshold for two passes
    std::string cal_dump;               ///< --loop-cal-dump: the collected syndromes
    std::string stats_path;             ///< --loop-stats: the token/pass distribution
    /// The adapter's content hash and its effective pass count, with the adaptive settings: what keys a
    /// conversation's saved state, so it never restores across loop settings (0: no adapter).
    uint64_t identity = 0;

    bool on() const { return passes >= 2; }
    /// The pass a token uses given its two syndromes: 1 when the first is at most `tau_p1`, 2 when the second is at
    /// most `tau_p2`, else the full depth.
    int decide_pass(float syn1, float syn2) const {
        if (syn1 <= tau_p1) return 1;
        if (passes >= 3 && syn2 <= tau_p2) return 2;
        return passes;
    }
    int64_t core_len() const { return core_le - core_lb; }
    bool in_core(int64_t layer) const { return layer >= core_lb && layer < core_le; }
    /// The visits of `layer` per token: T in the core, else 1.
    int visits(int64_t layer) const { return on() && in_core(layer) ? passes : 1; }
    /// Every layer's visits, for the expert placement's weights.
    std::vector<int> visit_counts() const;
    int slot(int idx) const;
    bool has_mixer(int64_t layer) const;
};

/// One visit of a layer.
struct Visit {
    int64_t layer = 0;          ///< the physical layer (weights, experts, residency)
    int pass = 0;               ///< also the visit's ordinal among its layer's visits: 0 is the base state
    int core = -1;              ///< the visit's index in the core, -1 outside it
    bool final = true;          ///< the layer's last visit of the token
    bool save_anchor = false;   ///< R entering the visit is kept as ANCHOR
    bool entry = false;         ///< the workspace entry runs before the visit
    int mixer = -1;             ///< the cross-pass mixer before the visit, an index of the adapter's mixer table
    int lora = -1;              ///< the visit's LoRA set, an index of the adapter's LoRA table
    bool save_mprev = false;    ///< R after the visit is kept as M
    bool materialize = false;   ///< R after the visit is written in full: the next visit reads it whole
};

/// Whether a stage [lb, le) runs the core's extra passes: the adapter is on and the stage holds the whole core.
bool runs(const Config& c, int64_t lb, int64_t le);
/// A stage that holds part of the core: a split must not cut there.  False with `err` naming the cut.
bool check_stage(const Config& c, int64_t lb, int64_t le, std::string& err);
/// A layer split whose stages start at `first` (first[0] = 0, increasing) over `n_layers`: false with `err` naming the
/// first cut that lands inside the core, so that every pass of a token runs on one card.
bool check_cuts(const Config& c, const std::vector<int>& first, int64_t n_layers, std::string& err);
/// Of a layer split whose stages start at `first` (first[0] = 0, increasing) over `n_layers`, the stage that runs the
/// core's passes (`runs`), whose card holds the adapter's tables and every loop buffer; -1 when none does (the adapter is
/// off, or a cut lands inside the core).
int core_stage(const Config& c, const std::vector<int>& first, int64_t n_layers);
/// The stage's visits in order.  A stage that does not run the core visits each of its layers once, still with the
/// coda's LoRAs where it holds them.
std::vector<Visit> schedule(const Config& c, int64_t lb, int64_t le);
/// The extra visits (pass >= 1) a stage [lb, le) holds of `layer`.
int extra_visits(const Config& c, int64_t lb, int64_t le, int64_t layer);

/// The host fold, in double, rounded to float once.  B_eff[o][k] = b[o][k] (1 + pd[k] + rd[k]) alpha / rank; a null
/// pd/rd (the coda, or no per-pass conditioning) is a gate of 1.
std::vector<float> fold_lora_b(const float* b, int out, int rank, const float* pd, const float* rd, double alpha);
/// base + pass_row + rem_row per element, tanh'd when asked; a null row adds nothing.
std::vector<float> fold_gate(const float* base, const float* pass_row, const float* rem_row, int64_t n, bool tanh_it);

}  // namespace basalt::model::loop
