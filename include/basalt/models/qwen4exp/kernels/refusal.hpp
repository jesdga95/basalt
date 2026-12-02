// include/basalt/models/qwen4exp/kernels/refusal.hpp - the qwen4exp refusal-direction bank: an external
// controlvector GGUF of unit directions, one per layer, applied to the post-MoE residual stream after
// layer l's FFN write - the same site the control vector (cvec) applies, and the same projection
// (h <- h - (h . v_l) v_l).  Mirrors the Inkling 2 --ablate implementation (site=stream_moe, project away)
// for Flash-Next's format: 47 direction tensors (layers 1..47), one unit row per layer, no scale.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels {

struct RefusalBank {
    const float* dir = nullptr;   ///< device, n_layers * n_embd: unit v_l, zero rows elsewhere
    const float* s = nullptr;     ///< device, n_layers: 1.0 = steered, 0 = the layer is not steered
    const int* on = nullptr;      ///< device int: 0 = this request runs the stock model
    int first = 0, last = -1;     ///< the steered layers, inclusive
    int64_t n_embd = 0, hc = 0;
    bool loaded() const { return dir != nullptr; }
    /// Layer l's FFN write is followed by the direction (with a real direction there).  Decided at load time,
    /// never per request: it changes where the residual write happens, so the graphs depend on it.
    bool covers(int64_t l) const { return loaded() && l >= first && l <= last && l < (int64_t) steered.size() && steered[(size_t) l]; }
    std::vector<bool> steered;    ///< host copy of s_l != 0
};

/// The loaded bank (empty until `refusal_upload`).
const RefusalBank& refusal();

/// Upload a bank built by the loader: `dir` is n_layers * n_embd (unit rows, zero rows for unsteered layers),
/// `s` n_layers (1.0 = steered, 0 elsewhere).  Starts ON.
bool refusal_upload(const std::vector<float>& dir, const std::vector<float>& s, int64_t n_layers,
                    int64_t n_embd, int64_t hc, std::string& err);

/// A split: put the loaded bank's tables on the CURRENT device too (refusal_apply uses the tables of the device
/// it runs on, and every stage of a layer split or a prompt split applies the direction on its own card).
/// No-op without a bank or when this device has them already.
bool refusal_replicate(std::string& err);

/// The per-request switch, on every device that holds the bank.  Synchronizes them when it changes, so call it
/// between requests.
void refusal_set_enabled(bool on);
bool refusal_enabled();

/// Layer `layer`'s direction on T tokens' residual stacks (`R + t * r_ld`, hc streams of n_embd).  With `write`,
/// the pending FFN write `R += bo * 2 sigmoid(inj / hc)` (the fused read's arithmetic) is applied first, for
/// callers whose writes are folded into the next layer's read; without it, R must already hold the layer's output.
void refusal_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                   int64_t inj_ld, bool write, void* stream);

}  // namespace basalt::kernels
