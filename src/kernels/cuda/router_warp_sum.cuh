// The router's scalar and register-tiled warp reductions share the same addition order.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// The sums of 32 values across a warp's lanes, one value left a lane: lane l ends with the sum over the lanes of a[l].
// Each stage pairs the lanes xor 16, 8, 4, 2, 1 like warp_sum does and adds the same two numbers, so the bits are warp_sum's,
// but a lane trades half of its values for the partner's other half instead of shuffling all of them: 31 shuffles for the 32
// values where warp_sum takes 160.
__device__ __forceinline__ void warp_sums32(float (&a)[32], int lane) {
#define BASALT_SUMS_STAGE(N, MASK)                                        \
    {                                                                      \
        const bool hi = (lane & (MASK)) != 0;                              \
        _Pragma("unroll") for (int i = 0; i < (N); ++i) {                  \
            const float send = hi ? a[i] : a[i + (N)];                     \
            const float keep = hi ? a[i + (N)] : a[i];                     \
            a[i] = keep + __shfl_xor_sync(0xffffffffu, send, (MASK));      \
        }                                                                  \
    }
    BASALT_SUMS_STAGE(16, 16)
    BASALT_SUMS_STAGE(8, 8)
    BASALT_SUMS_STAGE(4, 4)
    BASALT_SUMS_STAGE(2, 2)
    BASALT_SUMS_STAGE(1, 1)
#undef BASALT_SUMS_STAGE
}

}  // namespace
}  // namespace basalt::kernels
