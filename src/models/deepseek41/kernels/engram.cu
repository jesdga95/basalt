// Engram: adapted from build_engram and engram_hash in the llama.cpp DeepSeek-V4.1 support (src/models/deepseek41.cpp).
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
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/throw.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) r += red[i];
    __syncthreads();
    return r;
}

// Stage: one (token, copy). Reads its stream, key copy and gate row; adds gate * value to its stream.
__device__ void engram_copy(const float* __restrict__ key, const float* __restrict__ value,
                            const float* __restrict__ gate_w, float keep, int n_embd, float rms_eps,
                            float* __restrict__ x, float* red) {
    const int n4 = n_embd >> 2;
    float xx = 0.f, kk = 0.f, xkg = 0.f;
    for (int i = threadIdx.x; i < n4; i += kThreads) {
        const float4 a = reinterpret_cast<const float4*>(x)[i];
        const float4 b = reinterpret_cast<const float4*>(key)[i];
        const float4 g = reinterpret_cast<const float4*>(gate_w)[i];
        xx = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, xx))));
        kk = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, kk))));
        xkg = fmaf(a.x * b.x, g.x, fmaf(a.y * b.y, g.y, fmaf(a.z * b.z, g.z, fmaf(a.w * b.w, g.w, xkg))));
    }
    xx = block_sum(xx, red);
    kk = block_sum(kk, red);
    xkg = block_sum(xkg, red);
    const float rx = rsqrtf(xx / (float) n_embd + rms_eps);
    const float rk = rsqrtf(kk / (float) n_embd + rms_eps);
    const float dot = xkg * rx * rk * rsqrtf((float) n_embd);
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float gate = keep / (1.f + expf(-copysignf(mag, dot)));
    for (int i = threadIdx.x; i < n4; i += kThreads) {
        float4 a = reinterpret_cast<const float4*>(x)[i];
        const float4 v = reinterpret_cast<const float4*>(value)[i];
        a.x = fmaf(v.x, gate, a.x); a.y = fmaf(v.y, gate, a.y); a.z = fmaf(v.z, gate, a.z); a.w = fmaf(v.w, gate, a.w);
        reinterpret_cast<float4*>(x)[i] = a;
    }
}

__global__ void engram_kernel(const float* __restrict__ kv, const float* __restrict__ gate_w,
                              const float* __restrict__ keep, int n_embd, float rms_eps, float* __restrict__ x) {
    __shared__ float red[kThreads / 32];
    const int t = blockIdx.x / kHcMult, c = blockIdx.x % kHcMult;
    const float* kvt = kv + (size_t) t * (kHcMult + 1) * n_embd;
    engram_copy(kvt + (size_t) c * n_embd, kvt + (size_t) kHcMult * n_embd, gate_w + (size_t) c * n_embd,
                keep ? keep[t] : 1.f, n_embd, rms_eps, x + ((size_t) t * kHcMult + c) * n_embd, red);
}

__device__ __forceinline__ float ue8m0_to_f32_dev(uint8_t u) {
    if (u == 0xFFu) return 0.0f;
    return u == 0u ? __uint_as_float(0x00400000u) : __uint_as_float((uint32_t) u << 23);
}

// Stage: one 32-value MXFP8 block (1 UE8M0 scale byte + 32 E4M3 code bytes) -> 32 floats, one lane per value.
__device__ __forceinline__ void engram_dequant_mxfp8_block(const uint8_t* __restrict__ src, int64_t blk,
                                                           float* __restrict__ dst, int lane) {
    const uint8_t* b = src + blk * 33;
    const float sc = __shfl_sync(0xffffffffu, lane == 0 ? ue8m0_to_f32_dev(b[0]) : 0.0f, 0);
    const uint8_t raw = b[1 + lane];
    const uint8_t code = (raw & 0x7Fu) == 0x7Fu ? 0u : raw;
    const float v = __half2float(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) code, __NV_E4M3));
    dst[blk * 32 + lane] = v * sc;
}

__global__ void __launch_bounds__(kThreads)
engram_dequant_mxfp8_kernel(const uint8_t* __restrict__ src, int64_t n_blocks, float* __restrict__ dst) {
    const int64_t blk = (int64_t) blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (blk < n_blocks) engram_dequant_mxfp8_block(src, blk, dst, threadIdx.x & 31);
}

struct EngramFitqDesc {
    int mode_id, V, L, kS_c, f_bits, sc, delta, W;
    float centre;
};
static __device__ __constant__ uint32_t kEngramFqK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static __device__ __constant__ uint32_t kEngramFqK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
static __device__ __constant__ EngramFitqDesc kEngramFqCodes[15] = {
    {19, 16, 32,  8, 0, 1, 0,  4,   1.5f},
    {17, 16, 32, 12, 0, 1, 0,  6,   1.0f},
    {16,  8, 32,  8, 0, 1, 0,  8,   7.5f},
    { 1,  8, 32, 10, 0, 1, 0, 10,  15.0f},
    { 1,  8, 32, 12, 0, 1, 0, 12,  15.0f},
    { 1,  4, 32,  7, 0, 1, 0, 14,  15.0f},
    { 2,  4, 32,  8, 0, 1, 0, 16,  22.5f},
    { 2,  4, 32, 10, 0, 1, 0, 20,  22.5f},
    { 1,  4, 32,  8, 1, 1, 8, 24,  19.0f},
    { 1,  4, 24,  6, 2, 1, 4, 28,  21.0f},
    { 2,  4, 32,  8, 2, 1, 4, 32,  28.5f},
    { 2,  4, 32, 10, 2, 1, 4, 36,  28.5f},
    { 2,  4, 32,  8, 3, 4, 7, 40, 114.5f},
    { 2,  4, 24,  6, 4, 3, 4, 44,  97.5f},
    { 3,  4, 32,  8, 4, 3, 4, 48, 120.0f},
};

__device__ __forceinline__ uint32_t read_u32_le(const uint8_t* __restrict__ p, int idx) {
    const uint8_t* q = p + (size_t) idx * 4u;
    return (uint32_t) q[0] | ((uint32_t) q[1] << 8) | ((uint32_t) q[2] << 16) | ((uint32_t) q[3] << 24);
}

__global__ void __launch_bounds__(128)
engram_dequant_fitq_kernel(int code_idx, float unit, const uint8_t* __restrict__ src, int64_t n_rows,
                           float* __restrict__ dst) {
    __shared__ uint32_t sm_w[48][128];
    const int tx = (int) threadIdx.x;
    const int64_t row = (int64_t) blockIdx.x * 128 + (int64_t) tx;
    if (row >= n_rows) return;
    const EngramFitqDesc& c = kEngramFqCodes[code_idx];
    const size_t rb = 2u + (size_t) c.W * 4u;
    const uint8_t* rp = src + (size_t) row * rb;
    __half_raw hr;
    hr.x = (unsigned short) ((unsigned) rp[0] | ((unsigned) rp[1] << 8));
    const float sc = __half2float(__half(hr));
    const uint8_t* wp = rp + 2;
    for (int i = 0; i < c.W; ++i) sm_w[i][tx] = read_u32_le(wp, i);
    const int n_steps = 256 / c.V;
    const int wc = (n_steps * c.kS_c + 31) / 32;
    const int B = n_steps * c.kS_c;
    const uint32_t l_mask = (c.L == 32) ? 0xFFFFFFFFu : ((1u << c.L) - 1u);
    float* out = dst + (size_t) row * 256;
    for (int t = 0; t < n_steps; ++t) {
        int s0 = (t + 1) * c.kS_c - c.L;
        if (s0 < 0) s0 += B;
        const int wi = s0 >> 5, off = s0 & 31;
        const uint32_t hi = sm_w[wi][tx];
        const uint32_t lo = sm_w[(wi + 1 < wc) ? (wi + 1) : 0][tx];
        const uint32_t st = (uint32_t) ((((uint64_t) hi << 32) | (uint64_t) lo) >> (64 - off - c.L)) & l_mask;
        const int ph = t & 3;
        const uint32_t A = st * kEngramFqK0[ph];
        const uint32_t Bw = st * kEngramFqK1[ph];
        uint32_t fw = 0u;
        if (c.f_bits == 1) fw = (sm_w[wc + (t >> 3)][tx] >> (t & 7)) & 0x01010101u;
        else if (c.f_bits == 2) fw = (sm_w[wc + (t >> 2)][tx] >> (2 * (t & 3))) & 0x03030303u;
        else if (c.f_bits == 4) fw = (sm_w[wc + (t >> 1)][tx] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
        else if (c.f_bits == 3) {
            const int g = t >> 3, s = t & 7;
            const uint32_t u0 = sm_w[wc + 3 * g + 0][tx];
            const uint32_t u1 = sm_w[wc + 3 * g + 1][tx];
            const uint32_t u2 = sm_w[wc + 3 * g + 2][tx];
            if (s == 0) fw = u0 & 0x07070707u;
            else if (s == 1) fw = (u0 >> 3) & 0x07070707u;
            else if (s == 2) fw = u1 & 0x07070707u;
            else if (s == 3) fw = (u1 >> 3) & 0x07070707u;
            else if (s == 4) fw = u2 & 0x07070707u;
            else if (s == 5) fw = (u2 >> 3) & 0x07070707u;
            else if (s == 6) fw = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            else fw = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
        const int nq = c.V / 4;
        for (int qi = 0; qi < nq; ++qi) {
            uint32_t cw = 0u;
            if (c.mode_id == 1) {
                const uint32_t X = (qi == 0) ? A : Bw;
                cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
            } else if (c.mode_id == 2) {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
            } else if (c.mode_id == 3) {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
            } else if (c.mode_id == 16) {
                cw = (qi == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
            } else if (c.mode_id == 17) {
                const uint32_t S = A - ((A >> 1) & 0x55555555u);
                cw = (S >> (2 * qi)) & 0x03030303u;
            } else {
                cw = (A >> (2 * qi)) & 0x03030303u;
            }
            for (int e = 0; e < 4; ++e) {
                const int v = 4 * qi + e;
                const uint32_t cv = (cw >> (8 * e)) & 0xFFu;
                const uint32_t fv = (c.f_bits > 0 && v < 4) ? ((fw >> (8 * v)) & 0xFFu) : 0u;
                const float q = (float) ((uint32_t) c.sc * cv + (uint32_t) c.delta * fv);
                out[t * c.V + v] = ((q - c.centre) * unit) * sc;
            }
        }
    }
}

}  // namespace

void engram_apply(const float* kv, const float* gate_w, const float* keep, int n_tokens, const EngramArgs& a,
                  float* x, void* stream) {
    if (a.n_embd % 4) basalt::throw_invalid("deepseek41 engram_apply: n_embd");
    engram_kernel<<<n_tokens * kHcMult, kThreads, 0, (cudaStream_t) stream>>>(kv, gate_w, keep, a.n_embd,
                                                                               a.rms_eps, x);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void engram_dequant_mxfp8_f32(const uint8_t* src, int64_t n_values, float* dst, void* stream) {
    if (n_values <= 0) return;
    if (n_values % 32 != 0) basalt::throw_invalid("deepseek41 engram_dequant_mxfp8_f32: n_values");
    const int64_t n_blocks = n_values / 32;
    constexpr int kWarpsPerBlock = kThreads / 32;
    const unsigned grid = (unsigned) ((n_blocks + kWarpsPerBlock - 1) / kWarpsPerBlock);
    engram_dequant_mxfp8_kernel<<<grid, kThreads, 0, (cudaStream_t) stream>>>(src, n_blocks, dst);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void engram_dequant_fitq_f32(int row_type, float unit, const uint8_t* src, int64_t n_rows, float* dst, void* stream) {
    if (n_rows <= 0) return;
    if (row_type < 260 || row_type >= 275) basalt::throw_invalid("deepseek41 engram_dequant_fitq_f32: row_type");
    const unsigned grid = (unsigned) ((n_rows + 127) / 128);
    engram_dequant_fitq_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(row_type - 260, unit, src, n_rows, dst);
    if (!stream) cudaStreamSynchronize(nullptr);
}

}  // namespace basalt::models::deepseek41
