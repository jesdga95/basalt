// src/kernels/cuda/fitq_rows_hi.cu - FITQ 2.0 INT8 MMA kernels for codes 8..14 (fq3..fq6) and plain8.
#include "fitq_rows_impl.cuh"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

using fitq_dev::kRowsWarps;
using fitq_dev::KSplitRedSmem;

template <int CodeIdx>
__global__ void __launch_bounds__(kRowsWarps * 32, 4) fitq_expert_hi_kernel(FitqExpertRowsArgs a) {
    __shared__ KSplitRedSmem red;
    fitq_dev::fitq_expert_rows_stage<CodeIdx>(blockIdx.x, blockIdx.y, threadIdx.x, red, nullptr, a);
}

template <int CodeIdx, bool SplitK>
__global__ void __launch_bounds__(kRowsWarps * 32) fitq_dense_hi_dec_kernel(FitqDenseRowsArgs a) {
    __shared__ KSplitRedSmem red;
    fitq_dev::fitq_dense_decode_stage<CodeIdx, SplitK>(blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z, threadIdx.x, red, nullptr, a);
}

template <int CodeIdx, int NT>
__global__ void __launch_bounds__(kRowsWarps * 32, 2) fitq_dense_hi_ws_kernel(FitqDenseRowsArgs a) {
    fitq_dev::fitq_dense_ws_stage<CodeIdx, NT>(blockIdx.x, blockIdx.y, threadIdx.x, nullptr, a);
}

template <bool SplitK>
__global__ void __launch_bounds__(kRowsWarps * 32) fitq_plain8_dec_kernel(FitqDenseRowsArgs a) {
    __shared__ KSplitRedSmem red;
    __shared__ fitq_dev::Plain8WarpSmem sm[kRowsWarps];
    fitq_dev::plain8_dense_decode_stage<SplitK>(blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z, threadIdx.x, red, sm[threadIdx.x >> 5], a);
}

template <int NT>
__global__ void __launch_bounds__(kRowsWarps * 32) fitq_plain8_ws_kernel(FitqDenseRowsArgs a) {
    __shared__ fitq_dev::Plain8WarpSmem sm[kRowsWarps];
    fitq_dev::plain8_dense_ws_stage<NT>(blockIdx.x, blockIdx.y, threadIdx.x, sm[threadIdx.x >> 5], a);
}

template <int CodeIdx>
void launch_expert_hi(const FitqExpertRowsArgs& a, cudaStream_t s) {
    const dim3 grid((unsigned) (a.n_mats * (a.n_out / 16)), (unsigned) a.n_groups_launch);
    launch_pdl(fitq_expert_hi_kernel<CodeIdx>, grid, dim3(kRowsWarps * 32), 0, s, a);
}

template <int CodeIdx, bool SplitK>
__global__ void __launch_bounds__(kRowsWarps * 32) fitq_dense_pair_hi_dec_kernel(FitqDensePairArgs a) {
    __shared__ KSplitRedSmem red;
    fitq_dev::fitq_dense_pair_decode_stage<CodeIdx, SplitK>(blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z,
                                                            threadIdx.x, red, nullptr, a);
}

template <bool SplitK>
__global__ void __launch_bounds__(kRowsWarps * 32) fitq_plain8_pair_dec_kernel(FitqDensePairArgs a) {
    __shared__ KSplitRedSmem red;
    __shared__ fitq_dev::Plain8WarpSmem sm[kRowsWarps];
    fitq_dev::plain8_dense_pair_decode_stage<SplitK>(blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z,
                                                     threadIdx.x, red, sm[threadIdx.x >> 5], a);
}

template <int CodeIdx>
void launch_dense_hi(const FitqDenseRowsArgs& a, cudaStream_t s) {
    const int bands = (a.n_groups * a.n_out) / 16;
    if (a.T <= 8) {
        const int sk = fitq_dense_decode_split_k(bands, a.n_in, a.T);
        if (sk > 1)
            launch_pdl(fitq_dense_hi_dec_kernel<CodeIdx, true>, dim3((unsigned) bands, 1u, (unsigned) sk), dim3(kRowsWarps * 32), 0, s, a);
        else
            launch_pdl(fitq_dense_hi_dec_kernel<CodeIdx, false>, dim3((unsigned) bands, 1u), dim3(kRowsWarps * 32), 0, s, a);
    } else if (a.T <= 32) {
        const dim3 grid((unsigned) ((bands + kRowsWarps - 1) / kRowsWarps), (unsigned) ((a.T + 31) / 32));
        launch_pdl(fitq_dense_hi_ws_kernel<CodeIdx, 4>, grid, dim3(kRowsWarps * 32), 0, s, a);
    } else {
        const dim3 grid((unsigned) ((bands + kRowsWarps - 1) / kRowsWarps), (unsigned) ((a.T + 63) / 64));
        launch_pdl(fitq_dense_hi_ws_kernel<CodeIdx, 8>, grid, dim3(kRowsWarps * 32), 0, s, a);
    }
}

template <int CodeIdx>
void launch_dense_pair_hi(const FitqDensePairArgs& a, cudaStream_t s) {
    if (a.T <= 8) {
        const int bands = a.n_out / 16;
        const int sk = fitq_dense_decode_split_k(bands, a.n_in, a.T);
        if (sk > 1)
            launch_pdl(fitq_dense_pair_hi_dec_kernel<CodeIdx, true>, dim3((unsigned) (2 * bands), 1u, (unsigned) sk),
                       dim3(kRowsWarps * 32), 0, s, a);
        else
            launch_pdl(fitq_dense_pair_hi_dec_kernel<CodeIdx, false>, dim3((unsigned) (2 * bands), 1u),
                       dim3(kRowsWarps * 32), 0, s, a);
    } else {
        launch_dense_hi<CodeIdx>({a.w0, a.s_row0, a.unit0, a.act, a.y0, a.n_in, a.n_out, 1, a.T, a.n_in}, s);
        launch_dense_hi<CodeIdx>({a.w1, a.s_row1, a.unit1, a.act, a.y1, a.n_in, a.n_out, 1, a.T, a.n_in}, s);
    }
}

}  // namespace

bool fitq_launch_rows_hi(int type, const FitqExpertRowsArgs& a, void* stream) {
    if (a.n_groups_launch <= 0) return true;
    cudaStream_t s = (cudaStream_t) stream;
    switch (type - cpu::kFitqTypeBase) {
        case 8:  launch_expert_hi<8>(a, s);  return true;
        case 9:  launch_expert_hi<9>(a, s);  return true;
        case 10: launch_expert_hi<10>(a, s); return true;
        case 11: launch_expert_hi<11>(a, s); return true;
        case 12: launch_expert_hi<12>(a, s); return true;
        case 13: launch_expert_hi<13>(a, s); return true;
        case 14: launch_expert_hi<14>(a, s); return true;
        default: return false;
    }
}

bool fitq_launch_dense_hi(int type, const FitqDenseRowsArgs& a, void* stream) {
    if (a.T <= 0) return true;
    cudaStream_t s = (cudaStream_t) stream;
    if (type == cpu::kFitqPlain8) {
        const int bands = (a.n_groups * a.n_out) / 16;
        if (a.T <= 8) {
            const int sk = fitq_dense_decode_split_k(bands, a.n_in, a.T);
            if (sk > 1)
                launch_pdl(fitq_plain8_dec_kernel<true>, dim3((unsigned) bands, 1u, (unsigned) sk), dim3(kRowsWarps * 32), 0, s, a);
            else
                launch_pdl(fitq_plain8_dec_kernel<false>, dim3((unsigned) bands, 1u), dim3(kRowsWarps * 32), 0, s, a);
        } else if (a.T <= 32) {
            const dim3 grid((unsigned) ((bands + kRowsWarps - 1) / kRowsWarps), (unsigned) ((a.T + 31) / 32));
            launch_pdl(fitq_plain8_ws_kernel<4>, grid, dim3(kRowsWarps * 32), 0, s, a);
        } else {
            const dim3 grid((unsigned) ((bands + kRowsWarps - 1) / kRowsWarps), (unsigned) ((a.T + 63) / 64));
            launch_pdl(fitq_plain8_ws_kernel<8>, grid, dim3(kRowsWarps * 32), 0, s, a);
        }
        return true;
    }
    switch (type - cpu::kFitqTypeBase) {
        case 8:  launch_dense_hi<8>(a, s);  return true;
        case 9:  launch_dense_hi<9>(a, s);  return true;
        case 10: launch_dense_hi<10>(a, s); return true;
        case 11: launch_dense_hi<11>(a, s); return true;
        case 12: launch_dense_hi<12>(a, s); return true;
        case 13: launch_dense_hi<13>(a, s); return true;
        case 14: launch_dense_hi<14>(a, s); return true;
        default: return false;
    }
}

bool fitq_launch_dense_pair_hi(int type, const FitqDensePairArgs& a, void* stream) {
    if (a.T <= 0) return true;
    cudaStream_t s = (cudaStream_t) stream;
    if (type == cpu::kFitqPlain8) {
        if (a.T <= 8) {
            const int bands = a.n_out / 16;
            const int sk = fitq_dense_decode_split_k(bands, a.n_in, a.T);
            if (sk > 1)
                launch_pdl(fitq_plain8_pair_dec_kernel<true>, dim3((unsigned) (2 * bands), 1u, (unsigned) sk),
                           dim3(kRowsWarps * 32), 0, s, a);
            else
                launch_pdl(fitq_plain8_pair_dec_kernel<false>, dim3((unsigned) (2 * bands), 1u),
                           dim3(kRowsWarps * 32), 0, s, a);
        } else {
            fitq_launch_dense_hi(type, {a.w0, a.s_row0, a.unit0, a.act, a.y0, a.n_in, a.n_out, 1, a.T, a.n_in}, stream);
            fitq_launch_dense_hi(type, {a.w1, a.s_row1, a.unit1, a.act, a.y1, a.n_in, a.n_out, 1, a.T, a.n_in}, stream);
        }
        return true;
    }
    switch (type - cpu::kFitqTypeBase) {
        case 8:  launch_dense_pair_hi<8>(a, s);  return true;
        case 9:  launch_dense_pair_hi<9>(a, s);  return true;
        case 10: launch_dense_pair_hi<10>(a, s); return true;
        case 11: launch_dense_pair_hi<11>(a, s); return true;
        case 12: launch_dense_pair_hi<12>(a, s); return true;
        case 13: launch_dense_pair_hi<13>(a, s); return true;
        case 14: launch_dense_pair_hi<14>(a, s); return true;
        default: return false;
    }
}

}  // namespace basalt::kernels
