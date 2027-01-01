// src/kernels/cuda/fitq_rows_lo.cu - FITQ 2.0 INT8 MMA kernels for codes 0..7 (fq0p5..fq2p5).
#include "fitq_rows_impl.cuh"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

using fitq_dev::kRowsWarps;
using fitq_dev::KSplitRedSmem;
using fitq_dev::WarpTileSmem;

template <int CodeIdx>
__global__ void __launch_bounds__(kRowsWarps * 32, 4) fitq_expert_lo_kernel(FitqExpertRowsArgs a) {
    __shared__ KSplitRedSmem red;
    if constexpr (CodeIdx < 5) {
        __shared__ WarpTileSmem smem[kRowsWarps];
        fitq_dev::fitq_expert_rows_stage<CodeIdx>(blockIdx.x, blockIdx.y, threadIdx.x, red, smem, a);
    } else {
        fitq_dev::fitq_expert_rows_stage<CodeIdx>(blockIdx.x, blockIdx.y, threadIdx.x, red, nullptr, a);
    }
}

template <int CodeIdx, bool SplitK>
__global__ void __launch_bounds__(kRowsWarps * 32, 4) fitq_dense_lo_dec_kernel(FitqDenseRowsArgs a) {
    __shared__ KSplitRedSmem red;
    if constexpr (CodeIdx < 5) {
        __shared__ WarpTileSmem smem[kRowsWarps];
        fitq_dev::fitq_dense_decode_stage<CodeIdx, SplitK>(blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z, threadIdx.x, red, smem, a);
    } else {
        fitq_dev::fitq_dense_decode_stage<CodeIdx, SplitK>(blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z, threadIdx.x, red, nullptr, a);
    }
}

template <int CodeIdx, int NT>
__global__ void __launch_bounds__(kRowsWarps * 32, 2) fitq_dense_lo_ws_kernel(FitqDenseRowsArgs a) {
    if constexpr (CodeIdx < 5) {
        __shared__ WarpTileSmem smem[kRowsWarps];
        fitq_dev::fitq_dense_ws_stage<CodeIdx, NT>(blockIdx.x, blockIdx.y, threadIdx.x, smem, a);
    } else {
        fitq_dev::fitq_dense_ws_stage<CodeIdx, NT>(blockIdx.x, blockIdx.y, threadIdx.x, nullptr, a);
    }
}

template <int CodeIdx>
void launch_expert_lo(const FitqExpertRowsArgs& a, cudaStream_t s) {
    const dim3 grid((unsigned) (a.n_mats * (a.n_out / 16)), (unsigned) a.n_groups_launch);
    launch_pdl(fitq_expert_lo_kernel<CodeIdx>, grid, dim3(kRowsWarps * 32), 0, s, a);
}

template <int CodeIdx, bool SplitK>
__global__ void __launch_bounds__(kRowsWarps * 32) fitq_dense_pair_lo_dec_kernel(FitqDensePairArgs a) {
    __shared__ KSplitRedSmem red;
    if constexpr (CodeIdx < 5) {
        __shared__ WarpTileSmem smem[kRowsWarps];
        fitq_dev::fitq_dense_pair_decode_stage<CodeIdx, SplitK>(blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z,
                                                                threadIdx.x, red, smem, a);
    } else {
        fitq_dev::fitq_dense_pair_decode_stage<CodeIdx, SplitK>(blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z,
                                                                threadIdx.x, red, nullptr, a);
    }
}

template <int CodeIdx>
void launch_dense_lo(const FitqDenseRowsArgs& a, cudaStream_t s) {
    const int bands = (a.n_groups * a.n_out) / 16;
    if (a.T <= 8) {
        const int sk = fitq_dense_decode_split_k(bands, a.n_in, a.T);
        if (sk > 1)
            launch_pdl(fitq_dense_lo_dec_kernel<CodeIdx, true>, dim3((unsigned) bands, 1u, (unsigned) sk), dim3(kRowsWarps * 32), 0, s, a);
        else
            launch_pdl(fitq_dense_lo_dec_kernel<CodeIdx, false>, dim3((unsigned) bands, 1u), dim3(kRowsWarps * 32), 0, s, a);
    } else if (a.T <= 32) {
        const dim3 grid((unsigned) ((bands + kRowsWarps - 1) / kRowsWarps), (unsigned) ((a.T + 31) / 32));
        launch_pdl(fitq_dense_lo_ws_kernel<CodeIdx, 4>, grid, dim3(kRowsWarps * 32), 0, s, a);
    } else {
        const dim3 grid((unsigned) ((bands + kRowsWarps - 1) / kRowsWarps), (unsigned) ((a.T + 63) / 64));
        launch_pdl(fitq_dense_lo_ws_kernel<CodeIdx, 8>, grid, dim3(kRowsWarps * 32), 0, s, a);
    }
}

template <int CodeIdx>
void launch_dense_pair_lo(const FitqDensePairArgs& a, cudaStream_t s) {
    if (a.T <= 8) {
        const int bands = a.n_out / 16;
        const int sk = fitq_dense_decode_split_k(bands, a.n_in, a.T);
        if (sk > 1)
            launch_pdl(fitq_dense_pair_lo_dec_kernel<CodeIdx, true>, dim3((unsigned) (2 * bands), 1u, (unsigned) sk),
                       dim3(kRowsWarps * 32), 0, s, a);
        else
            launch_pdl(fitq_dense_pair_lo_dec_kernel<CodeIdx, false>, dim3((unsigned) (2 * bands), 1u),
                       dim3(kRowsWarps * 32), 0, s, a);
    } else {
        launch_dense_lo<CodeIdx>({a.w0, a.s_row0, a.unit0, a.act, a.y0, a.n_in, a.n_out, 1, a.T, a.n_in}, s);
        launch_dense_lo<CodeIdx>({a.w1, a.s_row1, a.unit1, a.act, a.y1, a.n_in, a.n_out, 1, a.T, a.n_in}, s);
    }
}

}  // namespace

bool fitq_launch_rows_lo(int type, const FitqExpertRowsArgs& a, void* stream) {
    if (a.n_groups_launch <= 0) return true;
    cudaStream_t s = (cudaStream_t) stream;
    switch (type - cpu::kFitqTypeBase) {
        case 0: launch_expert_lo<0>(a, s); return true;
        case 1: launch_expert_lo<1>(a, s); return true;
        case 2: launch_expert_lo<2>(a, s); return true;
        case 3: launch_expert_lo<3>(a, s); return true;
        case 4: launch_expert_lo<4>(a, s); return true;
        case 5: launch_expert_lo<5>(a, s); return true;
        case 6: launch_expert_lo<6>(a, s); return true;
        case 7: launch_expert_lo<7>(a, s); return true;
        default: return false;
    }
}

bool fitq_launch_dense_lo(int type, const FitqDenseRowsArgs& a, void* stream) {
    if (a.T <= 0) return true;
    cudaStream_t s = (cudaStream_t) stream;
    switch (type - cpu::kFitqTypeBase) {
        case 0: launch_dense_lo<0>(a, s); return true;
        case 1: launch_dense_lo<1>(a, s); return true;
        case 2: launch_dense_lo<2>(a, s); return true;
        case 3: launch_dense_lo<3>(a, s); return true;
        case 4: launch_dense_lo<4>(a, s); return true;
        case 5: launch_dense_lo<5>(a, s); return true;
        case 6: launch_dense_lo<6>(a, s); return true;
        case 7: launch_dense_lo<7>(a, s); return true;
        default: return false;
    }
}

bool fitq_launch_dense_pair_lo(int type, const FitqDensePairArgs& a, void* stream) {
    if (a.T <= 0) return true;
    cudaStream_t s = (cudaStream_t) stream;
    switch (type - cpu::kFitqTypeBase) {
        case 0: launch_dense_pair_lo<0>(a, s); return true;
        case 1: launch_dense_pair_lo<1>(a, s); return true;
        case 2: launch_dense_pair_lo<2>(a, s); return true;
        case 3: launch_dense_pair_lo<3>(a, s); return true;
        case 4: launch_dense_pair_lo<4>(a, s); return true;
        case 5: launch_dense_pair_lo<5>(a, s); return true;
        case 6: launch_dense_pair_lo<6>(a, s); return true;
        case 7: launch_dense_pair_lo<7>(a, s); return true;
        default: return false;
    }
}

}  // namespace basalt::kernels
