// src/kernels/cuda/native_mmvq_kquant.cu - native_mmvq's calls of 2 to 8 columns for Q4_K, Q5_K and Q6_K
// (native_mmvq_files.hpp). Built with --use_fast_math like native_mmvq.cu, whose bits a column keeps.
#include "native_mmvq_files.hpp"

#include "native_mmvq_common.cuh"
#include "native_mmvq_q6k.cuh"
#include "native_mmvq_multi.cuh"
#include "native_mmvq_staged.cuh"

namespace basalt::kernels::mmvq_files {

void launch_kquant_columns(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                           void* stream) {
    if (ggml_type == 12) launch_multi<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
    else if (ggml_type == 13) launch_multi<Q5KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
    else launch_multi<Q6KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void load_kquant_columns() { cuda_launch::load_module<native_mmvq_multi_kernel<Q4KTraits, 2, WARPS, 1>>(); }

}  // namespace basalt::kernels::mmvq_files
