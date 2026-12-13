// include/basalt/models/qwen4exp/loop_hooks.hpp - Qwen4's hooks into the shared looped adapter (basalt/model/loop/):
// the LoRA targets the checkpoint may carry, and the recurrent state each visit of the schedule reads and writes.
//
// An extra pass reuses the physical layer's weights and experts.  Its GDN/QSA states are extra session slots that
// follow the stage's base ones: for the stage [lb, le) holding the core, GDN ordinals gdn(le) + (p-1) core_gdn + k and
// QSA ordinals qsa(le) + (p-1) core_qsa + k, with gdn(le)/qsa(le) the first ordinals past the stage and k the layer's
// index among the core's GDN (QSA) layers (on the whole model, n_gdn and n_qsa).  Pass 0 is the layer's base ordinal.
//
// Without an adapter (a null `LoopAdapter*`) every helper is the stock model: no extra slot, one visit per layer.
#pragma once

#include "basalt/model/loop/adapter.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

using LoopAdapter = model::loop::Adapter;

enum LoopTarget : int {
    kLoopQkv, kLoopZ, kLoopA, kLoopB, kLoopOut,   // GDN
    kLoopQ, kLoopK, kLoopV, kLoopO,               // QSA
    kLoopGate, kLoopShGate, kLoopShUp, kLoopShDown,
    kLoopTargets
};
inline constexpr const char* kLoopTargetNames[kLoopTargets] = {
    "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b",
    "linear_attn.out_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"};
inline bool loop_target_qsa(int t) { return t >= kLoopQ && t <= kLoopO; }
inline bool loop_target_gdn(int t) { return t <= kLoopOut; }

/// The model as the checkpoint reader checks it: widths, the core's bounds (layer 1's PLE block and the head's read stay
/// outside it), and which targets exist on which layer.  Nonzero LoRA B is refused: the prompt path cannot apply every
/// target.
model::loop::ModelSpec loop_model_spec(const ModelGeometry& g);

/// A visit of the schedule with the state slots its layer reads and writes (-1 where the layer has none of that kind).
struct LoopStep : model::loop::Visit {
    int64_t gdn_slot = -1;
    int64_t qsa_slot = -1;
    // adaptive gate (opt-in): the kept pass outputs, the syndromes and the final pick
    bool gate_save_p0 = false;         ///< the last core visit of pass 0: save R and its syndrome
    bool gate_save_p1 = false;         ///< the last core visit of pass 1: save R and its syndrome (three passes)
    bool gate_select = false;          ///< the last core visit of the last pass: pick each token's pass output
    // 1x cache (opt-in): snapshot/restore around the passes over the same core state slots
    bool state_save_pre = false;       ///< before the core's pass 0
    bool state_save_post = false;      ///< after the core's pass 0
    bool state_restore_pre = false;    ///< before every extra pass
    bool state_restore_post = false;   ///< after the last extra pass: the pass-0 anchor stays cached
};

/// Whether the adapter's extra passes run in the stage [lb, le).
bool loop_runs(const LoopAdapter* a, int64_t lb, int64_t le);
/// The extra GDN / QSA state slots the stage [lb, le) carries (0 where the loop does not run there).
int64_t loop_extra_gdn(const ModelGeometry& g, const LoopAdapter* a, int64_t lb, int64_t le);
int64_t loop_extra_qsa(const ModelGeometry& g, const LoopAdapter* a, int64_t lb, int64_t le);
int64_t loop_extra_gdn(const ModelGeometry& g, const model::loop::Config& c, int64_t lb, int64_t le);
int64_t loop_extra_qsa(const ModelGeometry& g, const model::loop::Config& c, int64_t lb, int64_t le);
/// The stage's visits in order, with their state slots. `with_gate` off for prefill: the adaptive gate reads the decode
/// window's pass outputs and is not applied to prompt tokens (the source tree's prefill path has no gate either).
std::vector<LoopStep> loop_steps(const ModelGeometry& g, const LoopAdapter* a, int64_t lb, int64_t le, bool with_gate = true);

inline const kernels::LoopLora* loop_lora(const LoopAdapter* a, const LoopStep& s, int target) {
    return a != nullptr ? a->lora(s, target) : nullptr;
}

/// Reads the checkpoint at `path` with `passes` (0: its num_passes) against the model (host only): before a layer split
/// is planned, which prices the core's extra passes and must not cut the core.
bool loop_checkpoint_read(const std::string& path, int passes, const ModelGeometry& g, model::loop::Checkpoint& ck,
                          std::string& err);
/// The card the adapter's tables go on: under a layer split whose later stages start at `split_at` on `split_devs`, the
/// card of the stage that runs the core; -1 (the current card) on one card, in peer mode and when the first stage holds it.
int loop_device(const model::loop::Config& c, const std::vector<int64_t>& split_at, const std::vector<int>& split_devs,
                int64_t n_layers);
/// Uploads `ck` into `a` on the current device; `summary` describes it.
bool loop_adapter_upload(const model::loop::Checkpoint& ck, LoopAdapter& a, std::string& summary, std::string& err);

}  // namespace basalt::core
