// include/basalt/prefill/f16_gemm.hpp - the wide FP16 product of prompt processing on the FP16-accumulate tensor cores.
//
// Y[T, N] = X[T, K] . W[N, K]^T, X and W FP16.  Below sm_90 the tensor cores may run m16n8k16 slower with an FP32
// accumulator, the form of cuBLAS's FP32-output products, than with an FP16 one.  Here they accumulate 64 columns in FP16 and
// the block adds those partial sums in FP32.  A partial is rounded to 11 bits and the errors of K / 16 roundings average out, so over a row the error stays under that of the
// BF16 rounding its rows leave with (8 bits).  A partial past FP16's range makes its sum non-finite: the block then runs
// again with FP32 accumulators, and those sums alone take the second run's value, so the range is FP32's.  The order of
// additions depends on K alone and a sum's form on its own partials: a token's bits do not depend on the rows beside it.
#pragma once
#include <cstdint>

namespace basalt::prefill::f16 {
enum class Out { FP32, BF16 };
/// Whether the kernel takes these operands: an even N, K a multiple of 64, X and W on 16 bytes, Y rows of even stride on two
/// values.  False in a build for sm_90 or later.
bool supported(const uint16_t* X, const uint16_t* W, const void* Y, Out out, int64_t T, int64_t N, int64_t K, int64_t ldy);
/// Loads the kernels' module ahead of the first prompt.
void warm();
/// Y rows are ldy values apart.  `force_fp32`: every block accumulates in FP32 (the reference
/// form, for tests).
void gemm(const uint16_t* X, const uint16_t* W, void* Y, Out out, int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream,
          bool force_fp32 = false);
}  // namespace basalt::prefill::f16
