// include/basalt/models/qwen4exp/kernels/dflash2_tap.hpp - the block drafter's feature of a completed target layer: the
// mean of its hyper-connection streams (hc_mean), or the next layer's attention input, the gated mix of those streams that
// its first hyper-connection read writes (hc_block_input).
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// out[r * ld_out + c] = (sum over s of R[r][s][c]) / hc for rows r < rows, c < n: R holds `rows` rows of hc streams of
/// n values each ([rows][hc][n], fp32).
void dflash2_tap(const float* R, int64_t rows, int hc, int n, float* out, int64_t ld_out, void* stream);

/// out[r * ld_out + c] = x[r * ld_x + c] for rows r < rows, c < n (n a multiple of 4, fp32): a read's mixed rows.
void dflash2_tap_rows(const float* x, int64_t rows, int n, int64_t ld_x, float* out, int64_t ld_out, void* stream);

}  // namespace basalt::kernels
