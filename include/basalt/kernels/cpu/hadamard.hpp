// include/basalt/kernels/cpu/hadamard.hpp - the activation-side transform of Hadamard-folded experts.
//
// Some GGUFs (Agention's APR "Gyro" files) store their routed experts in a block-Hadamard-rotated basis: the
// encoder replaced each expert weight W by W' = W * diag(s) * H_b^T per block of b input columns, where H_b is
// the normalized Sylvester-Walsh-Hadamard matrix (entry (-1)^popcount(r & c) / sqrt(b)) and s a +/-1 sign
// vector of the input width.  The GGUF says so in its `prism.hadamard.*` metadata.  Since H_b is orthonormal and
// symmetric, W x = W' (H_b (s * x)): the runtime must apply y = H_b (s * x), per block of b values, to every
// activation that enters a folded weight - the gate/up input x and the down input h - before quantizing it.
// Skipping it on any path (CPU or GPU, decode or prompt) gives plausible-looking garbage, so a pack that carries
// rotated experts is refused by an engine path that cannot apply it.
//
// tools/convert/convert.py reads the metadata and writes the model's `experts.hadamard` section (and the expert
// layout as v9, so an engine without the rotation refuses the model).  The format:
//
//   # basalt hadamard v1 ...                      (comment lines start with #)
//   block 128                                     the rotation block (a power of two)
//   signs <width> <width x +1/-1>                 one line per sign-vector width (none = identity signs)
//   layer <l> <gate 0|1> <up 0|1> <down 0|1>      which roles of layer l are folded (gate == up: one input)
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::kernels::cpu {

struct HadamardSpec {
    int block = 0;                                  ///< 0: no Hadamard-folded experts
    std::map<int, std::vector<float>> signs;        ///< width -> +1/-1 per input value (empty: identity signs)
    std::vector<uint8_t> roles;                     ///< per layer: bit 0 gate, bit 1 up, bit 2 down
    // CUDA keeps its device-side copy here so it dies with the spec.
    mutable std::shared_ptr<void> device_state;
    bool any() const { return block > 0; }
    /// A layer outside the model is not folded: roles only ever covers the layers parse() was given.
    bool gu(int64_t layer) const {
        return block > 0 && layer >= 0 && (size_t) layer < roles.size() && (roles[(size_t) layer] & 3u) != 0;
    }
    bool down(int64_t layer) const {
        return block > 0 && layer >= 0 && (size_t) layer < roles.size() && (roles[(size_t) layer] & 4u) != 0;
    }
    // Defined here, not in hadamard.cpp: the CUDA library reads the signs through this and must not
    // depend on the CPU library at link time.
    const float* sign_vector(int width) const {
        const auto it = signs.find(width);
        return it == signs.end() ? nullptr : it->second.data();
    }
};

/// Parses the `experts.hadamard` section's text for a model of `n_layers` layers.  False with a reason when it is
/// malformed.
bool hadamard_parse(const std::string& text, int64_t n_layers, HadamardSpec& h, std::string& err);

/// In place: x[i] *= signs[i] (when signs is not null), then each block of `block` values -> H_block x / sqrt(block).
/// `n` must be a multiple of `block`.
void hadamard_rotate(float* x, int n, int block, const float* signs);

}  // namespace basalt::kernels::cpu
