// include/basalt/models/museglimmer/loop_hooks.hpp - Muse Glimmer's hooks into the shared looped adapter
// (basalt/model/loop/): the LoRA targets the checkpoint may carry, and the per-visit attention KV slot each visit of the
// schedule reads and writes.
//
// Glimmer is dense (one residual stream, no GDN/QSA recurrence), so a visit's only per-visit state is its attention KV.
// Base slots 0..n_layers-1 are the layers' own caches; for pass p >= 1 and core layer l a visit's slot is
//     n_layers + (p - 1) * (core_le - core_lb) + (l - core_lb)
// (design §6.1).  A window layer's slot is a ring of ring_cells(g) positions (fp16 under --kv nvfp4, layer_kv), a global
// layer's slot a full-context cache.  A stage [lb, le) that runs the core carries the extra slots of every core layer;
// their cells are appended in slot order to the stage's pool cell vectors (loop_extra_cells), after the base ones
// pool_cells lays out.
//
// Without an adapter (a null `LoopAdapter*`) every helper is the stock model: no extra slot, one visit per layer.
#pragma once

#include "basalt/model/loop/adapter.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "models/museglimmer/pack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

using LoopAdapter = model::loop::Adapter;

/// The LoRA targets a museglimmer adapter may carry (design §3): the seven required projections of the attention and the
/// MLP, then the optional `self_attn.gate` of the stacked qgkv product (slice [qd, 2 qd)).
enum LoopTarget : int {
    kLoopQ, kLoopK, kLoopV, kLoopO, kLoopGate, kLoopUp, kLoopDown, kLoopAttnGate, kLoopTargets
};
inline constexpr const char* kLoopTargetNames[kLoopTargets] = {
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "self_attn.gate"};
/// The targets a checkpoint must be able to name: targets [0, kLoopRequiredTargets) are the required seven, the
/// attention gate after them is the optional eighth.
inline constexpr int kLoopRequiredTargets = kLoopAttnGate;

/// The model as the checkpoint reader checks it: widths, the core's bounds (min_core_lb 4, max_core_le 48 so both ends
/// keep a global layer and the DFlash taps at layers 1 and 49 stay outside the core), the 7+1 targets, and which targets
/// exist on which layer (all of them on every layer: Glimmer's projections do not depend on the layer kind).
model::loop::ModelSpec loop_model_spec(const Geometry& g);

/// A visit of the schedule with the attention KV slot its layer reads and writes (-1: no slot).
struct LoopStep : model::loop::Visit {
    int64_t kv_slot = -1;
};

/// Whether the adapter's extra passes run in the stage [lb, le).
bool loop_runs(const LoopAdapter* a, int64_t lb, int64_t le);

/// The KV slot a visit of `layer` on `pass` reads and writes: the layer's own slot for pass 0, the extra slot n_layers +
/// (pass - 1) * core_len + (layer - core_lb) for a core layer's later pass, -1 for anything else.
int64_t loop_slot(const Geometry& g, const model::loop::Config& c, int64_t layer, int pass);

/// The extra global / window KV slots the stage [lb, le) carries: (T - 1) per core layer of that kind; 0 where the loop
/// does not run there.
int64_t loop_extra_global(const Geometry& g, const model::loop::Config& c, int64_t lb, int64_t le);
int64_t loop_extra_window(const Geometry& g, const model::loop::Config& c, int64_t lb, int64_t le);
int64_t loop_extra_global(const Geometry& g, const LoopAdapter* a, int64_t lb, int64_t le);
int64_t loop_extra_window(const Geometry& g, const LoopAdapter* a, int64_t lb, int64_t le);

/// The stage's extra slots' cells, appended in slot order as pool_cells lays the base ones out: a global slot's K and V
/// cells in `full`, a window slot's in `ring`, each the layer's own cell size (layer_kv).  Call after pool_cells for the
/// same stage; appends nothing where the loop does not run there.
void loop_extra_cells(const Geometry& g, KvType kv, const model::loop::Config& c, int64_t lb, int64_t le,
                      std::vector<uint64_t>& full, std::vector<uint64_t>& ring);
void loop_extra_cells(const Geometry& g, KvType kv, const LoopAdapter* a, int64_t lb, int64_t le,
                      std::vector<uint64_t>& full, std::vector<uint64_t>& ring);

/// The extra KV bytes one lane holds for the stage at `context` positions: the extra global slots' cells over `context`
/// and the extra window slots' over ring_cells(g).
uint64_t loop_extra_bytes(const Geometry& g, KvType kv, const model::loop::Config& c, int64_t lb, int64_t le,
                          int64_t context);
uint64_t loop_extra_bytes(const Geometry& g, KvType kv, const LoopAdapter* a, int64_t lb, int64_t le, int64_t context);

/// The stage's visits in order, with their KV slots.
std::vector<LoopStep> loop_steps(const Geometry& g, const LoopAdapter* a, int64_t lb, int64_t le);

/// The extra slots a conversation store carries as cells (Session::save_cells / restore_cells / cells_bytes): the
/// adapter's extra global slots of the whole model, in save order (pass 1..T-1, then core layer: loop_slot).  The
/// extra window slots travel in the ring checkpoint (Session::running_state); the base slots are the layers' own.
/// Empty without an adapter, at one pass, or when the loop does not run over the whole model.
std::vector<int64_t> loop_store_slots(const Geometry& g, const LoopAdapter* a);

/// The decode forward's FP32 product rows a LoRA target's delta adds to (design §3): the stacked qgkv rows, the o rows,
/// the MLP's gate rows, its up rows, or the down rows.
enum class LoopProduct : int { qgkv, o, gate, up, down };

/// Where a visit's delta lands: rows [offset, offset + width) of `product`'s FP32 product rows (the product's own row
/// stride is the caller's).  The slices of one product do not overlap.
struct LoopSlice {
    LoopProduct product = LoopProduct::qgkv;
    int64_t offset = 0, width = 0;
};

/// The target's slice in the decode forward; false for a target outside [0, kLoopTargets).
bool loop_decode_slice(const Geometry& g, int target, LoopSlice& out);

/// Reads the checkpoint at `path` with `passes` (0: its num_passes) against the model (host only): before a layer split
/// is planned, so a cut inside the core is refused.  The reader folds every per-pass gate (workspace entry, mixer,
/// LoRA B) into the host tables; the model keeps no gate math of its own.
bool loop_checkpoint_read(const std::string& path, int passes, const Geometry& g, model::loop::Checkpoint& ck,
                          std::string& err);

/// The card the adapter's tables go on: under a layer split whose stages start at `first` on `devices`, the card of the
/// stage that runs the core; -1 (the current card) on one card and when the first stage holds it.
int loop_device(const model::loop::Config& c, const std::vector<int>& first, const std::vector<int>& devices,
                int64_t n_layers);

/// Uploads `ck` into `a` on the current device; `summary` describes it.
bool loop_adapter_upload(const model::loop::Checkpoint& ck, LoopAdapter& a, std::string& summary, std::string& err);

/// The words the disk conversation cache appends for the loop: "loop <identity>" (the adapter's content hash and its
/// effective pass count, Config::identity, so a looped conversation never restores into an unlooped engine or across
/// pass counts); empty without an adapter and at one pass.
std::string loop_identity_words(const model::loop::Config& c);
std::string loop_identity_words(const LoopAdapter* a);

}  // namespace basalt::models::museglimmer
