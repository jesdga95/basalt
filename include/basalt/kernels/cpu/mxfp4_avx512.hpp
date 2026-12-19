// include/basalt/kernels/cpu/mxfp4_avx512.hpp - AVX-512 VNNI multi-token dot products for MXFP4 expert rows against
// Q8_0 activations, bitwise equal per token to ggml's single-token MXFP4 dot.
#pragma once

#include <cstddef>
#include <cstdint>

#include "basalt/kernels/cpu/swiglu.hpp"

namespace basalt::kernels::cpu {

/// Whether a layer's geometry fits these kernels (rows a multiple of 64 values, at most 16384).
bool mxfp4_512_fits(int n_embd, int n_ff) noexcept;

/// ff[t][r] = swiglu(glu, gate_r . a[t], up_r . a[t]) for rows [r0, r1); gate rows at blob, up at blob + up_off.
void mxfp4_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1);

/// out[t][r] = w_r . a[t] for rows [r0, r1).
void mxfp4_512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1);

/// ff[t][r] = relu(cap * tanh((w_r . a[t]) / cap))^2 for gateless MXFP4 up rows [r0, r1).
void mxfp4_512_up_relu2_rows(const uint8_t* w, size_t row_bytes, int n, float cap, const void* const* act, int nt,
                             float* const* ff, int r0, int r1);

/// In-place bijective permutation of a row-major MXFP4 W_down [n_embd][n_ff] matrix into column-major group layout.
/// Exact byte size is preserved (n_embd * (n_ff / 32) * 17 bytes); requires n_embd % 64 == 0 and n_ff % 32 == 0.
void mxfp4_permute_down_colmajor(uint8_t* down_blob, int n_embd, int n_ff);

/// Sparse AVX-512 FP32 W_down over column-major MXFP4 weights for rows [r0, r1) (multiples of 64).
/// Skips columns where ff[t][c] == 0 across all tokens in the batch.
void mxfp4_512_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1);

}  // namespace basalt::kernels::cpu
