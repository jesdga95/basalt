// include/basalt/models/qwen4exp/adapters.hpp - the places an adapter may change in a Qwen4-Exp model.
#pragma once

#include "basalt/adapter/adapter.hpp"
#include "basalt/adapter/bank.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

namespace basalt::models::qwen4exp {

/// A layer's projections. Attention layers have the first four, DeltaNet layers the next five, every layer the next three.
/// ExpertDown is the routed experts' (none in a dense model). Stream: the residual streams after the layer, a control vector's.
/// Q holds each head's query and gate.
enum class Proj : int { Q, K, V, O, Qkv, Z, Alpha, Beta, Out, Gate, Up, Down, ExpertDown, Stream, kCount };

inline int adapter_place(int64_t layer, Proj p) { return (int) layer * (int) Proj::kCount + (int) p; }

/// The places outside the layers: the output head and the token embedding, both over the file's whole vocabulary.
inline constexpr int kVocabRows = 248320;
inline int head_place(const core::ModelGeometry& g) { return adapter_place(g.n_layers, Proj{0}); }
inline int embed_place(const core::ModelGeometry& g) { return head_place(g) + 1; }

/// The projections whose work a peer card shares in a solo window, from its own weights and without an adapter's factors: the
/// routed experts and the DeltaNet mixer's heads (Verifier::gs_init).
inline bool on_peer(Proj p) { return p == Proj::ExpertDown || (p >= Proj::Qkv && p <= Proj::Out); }
/// Whether an adapter of the bank changes one of those.
bool touches_peer(const basalt::adapter::Bank& bank, int64_t layers);

/// Every place of the model, at the index adapter_place gives it; the ones a layer does not have carry no name.
basalt::adapter::Places adapter_places(const core::ModelGeometry& g);

}  // namespace basalt::models::qwen4exp
