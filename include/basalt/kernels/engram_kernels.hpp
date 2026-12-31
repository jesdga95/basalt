// include/basalt/kernels/engram_kernels.hpp - device-side expansion of Engram table rows.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// ggml type 43 (MXFP8: 33 B / 32 values: one E8M0 scale + 32 E4M3 codes), the Engram row format whose dequant runs
/// on the card (engram_mxfp8_dequant_f32).
bool engram_mxfp8_supported(int ggml_type) noexcept;

/// `n_rows` rows of 256 values, each row 8 blocks of 33 bytes (raw), to f32 [`n_rows` * 256]; bits equal
/// to the CPU expansion for every scale and code.
void engram_mxfp8_dequant_f32(const void* rows, int64_t n_rows, float* dst, void* stream);

}  // namespace basalt::kernels
