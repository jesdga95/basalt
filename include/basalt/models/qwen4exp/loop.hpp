// include/basalt/models/qwen4exp/loop.hpp - the looped adapter (--loop-adapter): the core layers run T times.
//
// The schedule over the layers [0, n_layers) with T passes and the core [cb, ce):
//
//   pass 0:     layers 0 .. ce-1; R after layer cb-1 is kept as ANCHOR, R after layer ce-1 as M (M_PREV)
//   pass p>=1:  layers cb .. ce-1 again; before core step 0 R = ENTRY_p(ANCHOR, M); before every core step i
//               R = MIXER_{p,i}(R, M); each step runs its layer with pass p's LoRAs on GDN/QSA state slots of its own;
//               M stays the output of pass p-1 for the whole pass and becomes this pass's output after step ce-1
//   coda:       layers ce .. n_layers-1 on pass 0; layers ce .. ce+coda-1 carry the coda LoRAs
//
// An extra pass reuses the physical layer's weights and experts.  Its GDN/QSA states are extra session slots that
// follow the base ones: GDN ordinals n_gdn + (p-1) core_gdn + k, QSA ordinals n_qsa + (p-1) core_qsa + k.  The per-pass
// gates read row slot(p-1) of every `*_pass` tensor and slot(T-1-p) of every `*_rem` tensor, slot(i) = clamp(i, 0,
// min(n_slots-1, max_slot)), max_slot = T_max - 2 (the checkpoint must give T_max, equal to max_trained_passes).
//
// The configuration and the schedule are host-only (no device), so a test can set them; the device tables are filled
// by loop_adapter_load.
#pragma once

#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/loop.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

struct LoopConfig {
    int passes = 0;                    ///< T; below 2 there is no adapter
    int64_t core_lb = 0, core_le = 0;  ///< the looped layers [core_lb, core_le)
    int64_t coda = 0;                  ///< layers after the core with coda LoRAs (pass 0)
    int n_slots = 0;                   ///< rows of every *_pass / *_rem tensor
    int max_slot = -1;                 ///< the slot cap, T_max - 2 (-1 for a one-pass checkpoint, which reads no slot)
    std::vector<int64_t> mixer_layers;  ///< physical layers carrying a cross-pass mixer
    uint64_t fingerprint = 0;          ///< all checkpoint/metadata bytes and the effective math/pass configuration
    bool on() const { return passes >= 2; }
    int64_t core_len() const { return core_le - core_lb; }
};

enum LoopTarget : int {
    kLoopQkv, kLoopZ, kLoopA, kLoopB, kLoopOut,   // GDN
    kLoopQ, kLoopK, kLoopV, kLoopO,               // QSA
    kLoopGate, kLoopShGate, kLoopShUp, kLoopShDown,
    kLoopTargets
};
/// The checkpoint's module name of each target (after "<group>.<i>.[layer.]").
inline constexpr const char* kLoopTargetNames[kLoopTargets] = {
    "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b",
    "linear_attn.out_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"};
inline bool loop_target_qsa(int t) { return t >= kLoopQ && t <= kLoopO; }
inline bool loop_target_gdn(int t) { return t <= kLoopOut; }

/// One layer step of the schedule.
struct LoopStep {
    int64_t layer = 0;       ///< the physical layer (weights, experts, residency)
    int pass = 0;
    int core = -1;           ///< the step's index in the core, -1 outside it
    int64_t gdn_slot = -1;   ///< the GDN state ordinal (GDN layers), else -1
    int64_t qsa_slot = -1;   ///< the QSA state ordinal (QSA layers), else -1
    bool entry = false;      ///< the workspace entry runs before the step
    int mixer = -1;          ///< the cross-pass mixer before the step: its index in LoopWeights::mixer
    int lora = -1;           ///< the step's LoRA set: its index in LoopWeights::lora
    bool save_anchor = false, save_mprev = false;   ///< R after the step is kept as ANCHOR / M
    bool materialize = false;   ///< R after the step is written in full (no write is left pending for the next read)
};

const LoopConfig& loop_config();
/// Sets the configuration (and drops any device tables of an earlier one).
void loop_configure(const LoopConfig& c);

int loop_slot(int idx, const LoopConfig& c);
int loop_tap_pass(int64_t layer);
/// Whether the loop runs over a stage [lb, le): an adapter is set and the stage holds the core and the last layer.
bool loop_runs(const ModelGeometry& g, int64_t lb, int64_t le);
/// The extra state slots a session of the layers [lb, le) carries.
int64_t loop_extra_gdn(const ModelGeometry& g, int64_t lb, int64_t le);
int64_t loop_extra_qsa(const ModelGeometry& g, int64_t lb, int64_t le);
/// The stage's steps: [lb, le) with base slots when the loop does not run there.
std::vector<LoopStep> loop_schedule(const ModelGeometry& g, int64_t lb, int64_t le);

/// The host fold, in double, rounded to float once.  B_eff[o][k] = b[o][k] (1 + pd[k] + rd[k]) alpha / rank; a null
/// pd/rd (the coda, or no per-pass conditioning) is a gate of 1.
std::vector<float> loop_fold_lora_b(const float* b, int out, int rank, const float* pd, const float* rd, double alpha);
/// base + pass_row + rem_row per element, tanh'd for the entry's state gate; a null row adds nothing.
std::vector<float> loop_fold_gate(const float* base, const float* pass_row, const float* rem_row, int64_t n, bool tanh_it);

/// The device tables of the loaded adapter.
struct LoopWeights {
    std::vector<kernels::LoopEntry> entry;   ///< [pass - 1]
    std::vector<kernels::LoopMixer> mixer;   ///< [(pass - 1) core_len + core step]
    std::vector<std::array<kernels::LoopLora, kLoopTargets>> lora;   ///< core sets as mixer, then the coda's
    void* arena = nullptr;
    uint64_t bytes = 0;
};
const LoopWeights& loop_weights();
void loop_set_weights(LoopWeights w);
/// The step's LoRA pair for `target`, or null.
inline const kernels::LoopLora* loop_lora(const LoopStep& s, int target) {
    const auto& w = loop_weights().lora;
    return s.lora >= 0 && (size_t) s.lora < w.size() && w[(size_t) s.lora][(size_t) target].on() ? &w[(size_t) s.lora][(size_t) target]
                                                                                                    : nullptr;
}

/// --loop-adapter: reads FILE (.safetensors) and its .json sibling, checks them against the geometry, folds T passes
/// (`passes` 0: checkpoint num_passes), uploads to the current device and sets the configuration.
bool loop_adapter_load(const std::string& path, int passes, const ModelGeometry& g, std::string& summary, std::string& err);

}  // namespace basalt::core
