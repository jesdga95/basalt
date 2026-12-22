// include/basalt/kernels/mx_vhead.hpp - the two-stage MXFP8 verify head (2-bit int8 tensor-core proxy scoring + exact
// MXFP8 tensor-core rescoring of rows near each column's top) for 1..64 columns at n_in = 2048, 3072, or 4096,
// bitwise equal on rescored rows to native_mxfp8_mmvq (type 46).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Widest column count mx_vhead accepts in a single call.
inline constexpr int kMxVheadMaxCols = 64;

/// The verify head's 2-bit copy of all n rows of an MXFP8 head (n_in in {2048, 3072, 4096}, n a multiple of 16),
/// fitted as head_proxy.cuh fits them and laid out for int8 tensor-core scoring.
size_t mx_vproxy_bytes(int n_in, int64_t n);
void mx_vproxy_pack(const void* mxfp8_rows, int n_in, int64_t n, void* proxy, void* stream);

/// The two-stage verify head for 1..kMxVheadMaxCols columns: y[j * n_out + r] is row r's approximate logit from the
/// copy, except for the rows within a margin of column j's 64th largest approximate logit, which are rescored exactly
/// (the bits of native_mxfp8_mmvq), however many there are, so a column's logits do not depend on the other columns.
/// The sampler's top-k list and the argmax come from the exact rows; the other rows keep their approximate logits, so
/// log-probabilities stay finite.  `scratch`: mx_vhead_scratch_bytes(), zeroed once before first use (each call leaves
/// it zeroed).
size_t mx_vhead_scratch_bytes();
bool mx_vhead_supported(int n_in, int n_out, int ncols);
/// `col_from` (device-readable, may be null: 0): the columns below it have their picks discarded, so they are left
/// approximate (no rescoring); at `ncols` or more nothing is scored and `y` is left as it was.
void mx_vhead(const void* proxy, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
              void* scratch, void* stream, const int* col_from = nullptr);

}  // namespace basalt::kernels
