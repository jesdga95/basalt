// include/basalt/kernels/mx_vhead.hpp - the two-stage MXFP8 verify head (2-bit int8 tensor-core proxy scoring + exact
// MXFP8 tensor-core rescoring of rows near each column's top) for 1..64 columns at n_in = 2048, 3072, or 4096,
// bitwise equal on rescored rows to native_mxfp8_mmvq (type 46).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
// Peer decode, 3072-wide input, up to 4 columns. Keep one global histogram.
void mx_vhead_slab(const void* proxy, int total, int start, const void* x, float* out, int rows, int pitch,
                   int cols, void* scratch, void* stream);
void mx_vhead_recut(const float* out, int rows, int cols, void* scratch, float depth, void* stream);


/// Widest column count mx_vhead accepts in a single call.
inline constexpr int kMxVheadMaxCols = 64;

/// The verify head's 2-bit copy of all n rows of an MXFP8 head (n_in in {2048, 3072, 4096}, n a multiple of 16),
/// fitted as head_proxy.cuh fits them and laid out for int8 tensor-core scoring.
size_t mx_vproxy_bytes(int n_in, int64_t n);
void mx_vproxy_pack(const void* mxfp8_rows, int n_in, int64_t n, void* proxy, void* stream);

/// The two-stage verify head for 1..kMxVheadMaxCols columns: y[j * ld_y + r] is row r's approximate logit from the
/// copy, except for the rows within a margin of column j's 64th largest approximate logit, which are rescored exactly
/// (the bits of native_mxfp8_mmvq), however many there are, so a column's logits do not depend on the other columns.
/// The sampler's top-k list and the argmax come from the exact rows; the other rows keep their approximate logits, so
/// log-probabilities stay finite.  `scratch`: mx_vhead_scratch_bytes(), zeroed once before first use (each call leaves
/// it zeroed).
size_t mx_vhead_scratch_bytes();
bool mx_vhead_supported(int n_in, int n_out, int ncols);
/// `col_from` (device-readable, may be null: 0): the columns below it have their picks discarded, so they are left
/// approximate (no rescoring); at `ncols` or more nothing is scored and `y` is left as it was.
/// `ld_y`: the stride of y's columns in floats (0: n_out, contiguous [ncols, n_out]); column j's rows are
/// y[j * ld_y, + n_out) and nothing in the gap [n_out, ld_y) is written, so one shard of a vocab-split head can
/// write its rows straight into the full logits.  A nonzero ld_y is at least n_out and a multiple of 4; y is
/// 16-byte aligned.
/// `depth` (0: none): the rows within `depth` logits of the column's best are rescored too, with a margin of 12, for a
/// sampler that keeps every row to that depth (min_p with no top_k: depth at least -log(min_p)).
void mx_vhead(const void* proxy, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
              void* scratch, void* stream, const int* col_from = nullptr, int64_t ld_y = 0, float depth = 0.0f);

/// mx_vhead's two stages, for a head split by rows over several cards (same arguments, same rules).  mx_vhead_score
/// writes every row's approximate logit and leaves in `scratch` each column's rescoring cutoff (mx_vhead_cutoffs: device
/// floats, column j's at [j]; -inf when the scores give no bound): a lower bound on the column's 64th largest
/// approximate logit of these rows, less the margin.  mx_vhead_rescore rescores exactly the rows at or above the
/// cutoffs.  Each shard's bound is a bound on the whole head's, so the elementwise maximum of the shards' cutoffs
/// (a 2-card all-max between the stages) still rescores every row within the margin of the whole head's 64th largest
/// approximate logit and skips the shard's rows that cannot reach the top 64.  mx_vhead is score then rescore.
void mx_vhead_score(const void* proxy, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* scratch,
                    void* stream, const int* col_from = nullptr, int64_t ld_y = 0, float depth = 0.0f);
float* mx_vhead_cutoffs(void* scratch);
void mx_vhead_rescore(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* scratch,
                      void* stream, const int* col_from = nullptr, int64_t ld_y = 0);

}  // namespace basalt::kernels
