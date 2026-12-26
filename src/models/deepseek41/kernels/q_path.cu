// DeepSeek-V4.1 query path: wq_a, q_norm, wq_b, RoPE on the last 64 dims of each head (build_attention41 in the
// llama.cpp DeepSeek-V4.1 support).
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
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/models/deepseek41/attn.hpp"

#include <cuda_runtime.h>

#include <stdexcept>

namespace basalt::models::deepseek41 {
namespace {

// Stage: y = x * rsqrt(mean(x^2) + eps) * w, in place, one block per row, and y's q8_1 blocks (kAttnQRank = 5 * 256).
__device__ __forceinline__ void rms_norm_1280_row(float* row, const float* w, float eps, size_t block0,
                                                  kernels::Q81Fm* __restrict__ xq) {
    static_assert(kAttnQRank == 5 * 256, "5 elements per thread");
    const int tid = (int) threadIdx.x;
    float v[5];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const float xk = row[tid + k * 256];
        v[k] = xk;
        ss = fmaf(xk, xk, ss);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ float part[8];
    if ((tid & 31) == 0) part[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float scale = rsqrtf(tot / (float) kAttnQRank + eps);
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int i = tid + k * 256;
        const float y = v[k] * scale * __ldg(w + i);
        row[i] = y;
        kernels::q8_1_store_fm(y, xq, block0 + (size_t) (i >> 5), tid & 31);
    }
}

__global__ void __launch_bounds__(256) rms_norm_rows_kernel(float* x, const float* __restrict__ w, float eps,
                                                            kernels::Q81Fm* __restrict__ xq) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const size_t row_idx = (size_t) blockIdx.x;
    rms_norm_1280_row(x + row_idx * kAttnQRank, w, eps, row_idx * (kAttnQRank / 32), xq);
}

}  // namespace

size_t q_path_scratch_bytes(int n_tokens) { return kernels::native_q8_1_bytes(kAttnQRank, n_tokens); }

void q_latent_norm(const QPathWeights& w, int n_tokens, float* qr, void* qr_q8_1, void* stream) {
    kernels::launch_pdl(rms_norm_rows_kernel, dim3(n_tokens), dim3(256), 0, (cudaStream_t) stream, qr, w.q_norm,
                        w.rms_eps, static_cast<kernels::Q81Fm*>(qr_q8_1));
}

void q_latent(const void* x_q8_1, const QPathWeights& w, int n_tokens, float* qr, void* qr_q8_1, void* stream) {
    if (n_tokens < 1 || n_tokens > kAttnMaxRows) throw std::invalid_argument("q_latent: n_tokens");
    kernels::native_mmvq(w.wq_a_type, w.wq_a, x_q8_1, qr, kAttnEmbd, kAttnQRank, n_tokens, stream);
    q_latent_norm(w, n_tokens, qr, qr_q8_1, stream);
}

void q_heads(const QPathWeights& w, int n_tokens, const int32_t* pos, const RopeTable& rope, const void* qr_q8_1,
             float* q, void* stream) {
    if (n_tokens < 1 || n_tokens > kAttnMaxRows) throw std::invalid_argument("q_heads: n_tokens");
    kernels::native_mmvq(w.wq_b_type, w.wq_b, qr_q8_1, q, kAttnQRank, kAttnHeads * kAttnHeadDim, n_tokens, stream);
    rope_rows(q, n_tokens * kAttnHeads, kAttnHeadDim, kAttnHeads, pos, rope, false, stream);
}

void q_path(const void* x_q8_1, const QPathWeights& w, int n_tokens, const int32_t* pos, const RopeTable& rope,
            void* qr_q8_1, float* qr, float* q, void* stream) {
    q_latent(x_q8_1, w, n_tokens, qr, qr_q8_1, stream);
    q_heads(w, n_tokens, pos, rope, qr_q8_1, q, stream);
}

}  // namespace basalt::models::deepseek41
