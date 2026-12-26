// include/basalt/models/qwen4exp/kernels/dflash2_tap.hpp - the block drafter's hc_mean feature of a completed target layer:
// the mean of its hyper-connection streams.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// out[r * ld_out + c] = (sum over s of R[r][s][c]) / hc for rows r < rows, c < n: R holds `rows` rows of hc streams of
/// n values each ([rows][hc][n]), fp32 (the windows) or bf16 (the prompt chunks), summed in stream order in fp32 and
/// rounded once to bf16.
/// n and ld_out are multiples of 4; `out` may be mapped host memory.
void dflash2_tap(const float* R, int64_t rows, int hc, int n, uint16_t* out, int64_t ld_out, void* stream);
void dflash2_tap(const uint16_t* R, int64_t rows, int hc, int n, uint16_t* out, int64_t ld_out, void* stream);

}  // namespace basalt::kernels
