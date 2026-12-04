// include/basalt/models/qwen4exp/kernels/dflash2_tap.hpp - the block drafter's feature of a completed target layer: the
// mean of its hyper-connection streams.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// out[r * ld_out + c] = (sum over s of R[r][s][c]) / hc for rows r < rows, c < n: R holds `rows` rows of hc streams of
/// n values each ([rows][hc][n], fp32).
void dflash2_tap(const float* R, int64_t rows, int hc, int n, float* out, int64_t ld_out, void* stream);

}  // namespace basalt::kernels
