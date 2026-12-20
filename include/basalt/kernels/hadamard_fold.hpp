// include/basalt/kernels/hadamard_fold.hpp - the prism Hadamard fold on a dense activation: the elementwise signs (D) and
// the normalized block Walsh-Hadamard (H), applied in either order. A folded linear's input is transformed D then H
// (x' = H·(D·x), so W_f·x' = W·D·H·H·D·x = W·x); the embedding inverse is H then D. H is orthonormal and its own inverse
// (Sylvester, scale 1/sqrt(block)); block = 1024, and every folded input dim is a multiple of it.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// Rows 0..T-1 of x (row t at x + t*cols) through the signs then the normalized block Walsh-Hadamard, into out;
/// `inverse` is the embedding order (H then D) instead of the folded-linear order (D then H). `sign` is the device
/// ±1 vector of length cols; cols is a multiple of `block`. The kernel stages each block-sized chunk in shared memory,
/// so x and out may be the same buffer.
void hadamard_fold(const float* x, const int8_t* sign, int cols, int block, int T, bool inverse, float* out,
                   void* stream);

/// The GDN ssm_out v-perm: the activation's value heads arrive in tiled order [hd, nk, rep] but the fold expects the
/// grouped order [hd, rep, nk].  Gather rows 0..T-1 of `in` (cols == hd*nk*rep) from tiled to grouped into `out`,
/// before the signs and rotation.
void vperm_gather(const float* in, float* out, int cols, int T, int hd, int nk, int rep, void* stream);

/// The fold with the v-perm fused: the load of rows 0..T-1 gathers the tiled [hd, nk, rep] value heads into the
/// grouped [hd, rep, nk] order (the grouped position c takes the tiled element (h, k, r) at h + hd*k + hd*nk*r) and
/// applies the signs, then the rotation.  Equivalent to vperm_gather followed by hadamard_fold (forward); x and out
/// may be the same buffer.
void hadamard_fold_perm(const float* x, const int8_t* sign, int cols, int block, int T, int hd, int nk, int rep,
                        float* out, void* stream);

}  // namespace basalt::kernels