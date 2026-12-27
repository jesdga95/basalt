// src/kernels/cuda/native_mmvq_files.hpp - what native_mmvq.cu and native_mmvq_kquant.cu (its calls of 2 to 8 columns for
// Q4_K, Q5_K and Q6_K) share.
#pragma once

#include "basalt/kernels/cuda_launch.hpp"

namespace basalt::kernels::mmvq_files {

/// native_mmvq's launch for ggml_type 12, 13 or 14 and 2 to 8 columns, the arguments checked by the caller.
void launch_kquant_columns(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                           void* stream);

void load_mmvq();
void load_kquant_columns();
/// Every entry point that launches passes through this.
inline void load_modules() { cuda_launch::load_together<load_mmvq, load_kquant_columns>(); }

}  // namespace basalt::kernels::mmvq_files
