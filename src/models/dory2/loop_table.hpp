// src/models/dory2/loop_table.hpp - the loop conditioning, per (n loops, loop k), as constant float vectors, computed at
// load from the host weights. No CUDA. A row holds, for each conditioned layer j (physical layers n_in..), scale = 1 +
// gamma(c), shift = beta(c), gate = 1 + gate(c), adapter_gate(c); then, for the loop seam, entry scale = 1 +
// entry_gamma(c), entry shift = entry_beta(c), input_mix(c), exit = (k == 0) + exit_gate(c).
// Rows are indexed by row(n, k) = n (n - 1) / 2 + k with n in 1..default_loops and k in 0..n-1. The output block
// uses row(n, n - 1).
#pragma once

#include "models/dory2/matrix.hpp"
#include "models/dory2/meta.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::dory2 {

/// A linear layer as stored: `w` (out x in, row-major, its type) and F32 bias `b` (out values; never null).
struct Head {
    Matrix w;
    const float* b = nullptr;
    int in = 0, out = 0;
};

/// The four heads of a conditioned layer: gamma, beta and gate are D x C, adapter_gate is R x C.
struct CondHeads {
    Head gamma, beta, gate, adapter_gate;
};

/// The conditioning weights, as host arrays. The caller keeps them alive.
struct LoopWeights {
    Head mlp0;                       ///< loop_conditioner.mlp.0: C x 2C
    Head mlp2;                       ///< loop_conditioner.mlp.2: C x C
    std::vector<CondHeads> layers;   ///< one per conditioned physical layer, in layer order
    Head entry_gamma, entry_beta, input_mix, exit_gate;   ///< the loop seam: D x C each
};

/// The row layout, from the geometry.
struct LoopShape {
    int dim = 0, cond = 0, rank = 0, n_cond = 0, max_loops = 0, default_loops = 0;

    size_t stride() const { return 3 * (size_t) dim + (size_t) rank; }   ///< floats per conditioned layer
    size_t scale_off(int j) const { return (size_t) j * stride(); }
    size_t shift_off(int j) const { return scale_off(j) + dim; }
    size_t gate_off(int j) const { return scale_off(j) + 2 * (size_t) dim; }
    size_t agate_off(int j) const { return scale_off(j) + 3 * (size_t) dim; }
    size_t entry_scale_off() const { return (size_t) n_cond * stride(); }
    size_t entry_shift_off() const { return entry_scale_off() + dim; }
    size_t input_mix_off() const { return entry_scale_off() + 2 * (size_t) dim; }
    size_t exit_off() const { return entry_scale_off() + 3 * (size_t) dim; }
    size_t row_floats() const { return entry_scale_off() + 4 * (size_t) dim; }

    /// The row of loop k (0-based) of n loops (1-based).
    static int row(int n, int k) { return n * (n - 1) / 2 + k; }
    /// Rows for n = 1..n_max.
    static size_t rows(int n_max) { return (size_t) n_max * (size_t) (n_max + 1) / 2; }
    size_t table_floats(int n_max) const { return rows(n_max) * row_floats(); }
};

inline LoopShape loop_shape(const Geometry& g) {
    LoopShape s;
    s.dim = g.n_embd;
    s.cond = g.cond_dim;
    s.rank = g.adapter_rank;
    s.n_cond = g.n_cond();
    s.max_loops = g.max_loops;
    s.default_loops = g.default_loops;
    return s;
}

/// Checks the head shapes of `w` against `s`. Empty when they fit.
std::string check_loop_weights(const LoopShape& s, const LoopWeights& w);

/// The conditioning vector c (s.cond floats) of loop k of n loops, for the tests and for one-off use.
void loop_conditioning(const LoopShape& s, const LoopWeights& w, int n, int k, float* c);

/// Fills `out` (s.table_floats(s.default_loops) floats) with every row for n = 1..default_loops. False with `err` when
/// the weights do not fit the shape.
bool build_loop_table(const LoopShape& s, const LoopWeights& w, float* out, std::string& err);

}  // namespace basalt::models::dory2
