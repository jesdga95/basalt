// src/models/ernie55/kernels/ops_window.cuh - the decode windows' fused launches of ops.cu: mHC pre with the norm,
// the q8_1 norms, SiTU-GLU and the merge gate writing q8_1, and their entry points.
#pragma once

#include "ops_common.cuh"

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/ernie55/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace basalt::models::ernie55 {

// ---- decode windows' fused launches (the bits of the sequences they replace) --------------------------------------

namespace {

struct Q81 {   // native_mmvq's q8_1 block: scale and sum as half2, 32 values
    half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

// native_mmvq.cu is built with --use_fast_math: its divisions are div.approx.ftz (gdn_window.cu's emulation)
__device__ __forceinline__ float div_approx_ftz(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ int8_t q8_quant_fm(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(div_approx_ftz(xi, d));
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

// Element e of a q8_1 vector, its warp holding the 32 elements of e's block in lane order: native_quantize_q8_1's bits.
__device__ __forceinline__ void q8_store(float v, Q81* y, size_t e) {
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    const float d = bk::q8_1_finite(div_approx_ftz(amax, 127.0f));
    y[e / 32].qs[e % 32] = q8_quant_fm(v, d, amax);
    if ((e & 31) == 0) y[e / 32].ds = bk::q8_1_ds(d, sum);
}

constexpr int kNormThreads = 256;   // row_norm.cu's rms_norm_rows: a 256-thread block, float4 columns i + 256 c
constexpr int kNormVec = 8;         // float4 a thread at most (cols <= 8192)

// Four consecutive elements e0.. of a q8_1 vector, the 8 lanes of an aligned group holding a block's 32 in lane order:
// native_quantize_q8_1's bits (its sum's butterfly: lanes 4 apart are its offset 16, 2 apart 8, 1 apart 4, then the
// components 2 and 1 apart).
__device__ __forceinline__ void q8_store4(float4 y, Q81* q, size_t e0) {
    float amax = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
    float s0 = y.x, s1 = y.y, s2 = y.z, s3 = y.w;
#pragma unroll
    for (int m = 4; m; m >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        s0 += __shfl_xor_sync(0xffffffffu, s0, m);
        s1 += __shfl_xor_sync(0xffffffffu, s1, m);
        s2 += __shfl_xor_sync(0xffffffffu, s2, m);
        s3 += __shfl_xor_sync(0xffffffffu, s3, m);
    }
    const float sum = (s0 + s2) + (s1 + s3);
    const float d = bk::q8_1_finite(div_approx_ftz(amax, 127.0f));
    Q81& b = q[e0 / 32];
    const size_t k = e0 % 32;
    b.qs[k] = q8_quant_fm(y.x, d, amax);
    b.qs[k + 1] = q8_quant_fm(y.y, d, amax);
    b.qs[k + 2] = q8_quant_fm(y.z, d, amax);
    b.qs[k + 3] = q8_quant_fm(y.w, d, amax);
    if (k == 0) b.ds = bk::q8_1_ds(d, sum);
}

// row_norm.cu's rms_norm_rows of the row this block holds (thread i: float4 columns i + 256 c, c < cols / 1024), into
// out (if set) and the q8_1 row q (if set). cols a multiple of 1024.
__device__ __forceinline__ void norm_finish(const float4 (&v)[kNormVec], int cols, const float* w, float eps, float* out,
                                            Q81* q) {
    __shared__ float red[kNormThreads / 32];
    const int nv = cols / (4 * kNormThreads);
    float ss = 0.f;
    for (int c = 0; c < nv; ++c) {
        ss = fmaf(v[c].x, v[c].x, ss);
        ss = fmaf(v[c].y, v[c].y, ss);
        ss = fmaf(v[c].z, v[c].z, ss);
        ss = fmaf(v[c].w, v[c].w, ss);
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < kNormThreads / 32; ++i) t += red[i];
    const float scale = rsqrtf(t / (float) cols + eps);
    for (int c = 0; c < nv; ++c) {
        const int i = threadIdx.x + c * kNormThreads;
        const float4 wv = make_float4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
        const float4 y = make_float4(v[c].x * scale * wv.x, v[c].y * scale * wv.y, v[c].z * scale * wv.z, v[c].w * scale * wv.w);
        if (out) reinterpret_cast<float4*>(out)[i] = y;
        if (q) q8_store4(y, q, (size_t) 4 * i);
    }
}

// mhc_mixes + mhc_pre + rms_norm_rows (+ native_quantize_q8_1) of a decode window: the blocks of mhc_partial_kernel; the
// last of a row's blocks to finish (cnt[t], which it resets) runs mhc_coef_ernie_kernel's warp, mhc_pre_kernel's sums
// and norm_finish for the row.
__global__ void __launch_bounds__(kThreads) mhc_pre_norm_kernel(const float* x, const float* __restrict__ fn,
                                                                const float* __restrict__ scale,
                                                                const float* __restrict__ base, int n_embd, float rms_eps,
                                                                float hc_eps, int sinkhorn_iters,
                                                                const float* __restrict__ norm_w, float norm_eps,
                                                                float* ws, unsigned* cnt, float* coef, float* x_norm,
                                                                Q81* xq) {
    bk::pdl_wait();
    __shared__ float red[kThreads / 32];
    __shared__ float cf[kHcCoef], mix[kHcCoef];
    __shared__ bool last;
    const int flat = kHcMult * n_embd;
    const int split = blockIdx.x, m = blockIdx.y, t = blockIdx.z;
    {   // mhc_partial_kernel
        const int len = flat / kHcSplits, b0 = split * len;
        const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * flat + b0);
        const float4* wv = reinterpret_cast<const float4*>(fn + (size_t) m * flat + b0);
        float dot = 0.f, ss = 0.f;
        for (int i = threadIdx.x; i < len / 4; i += kThreads) {
            const float4 a = xv[i], w = wv[i];
            dot = fmaf(a.x, w.x, dot); dot = fmaf(a.y, w.y, dot);
            dot = fmaf(a.z, w.z, dot); dot = fmaf(a.w, w.w, dot);
            if (m == 0) {
                ss = fmaf(a.x, a.x, ss); ss = fmaf(a.y, a.y, ss);
                ss = fmaf(a.z, a.z, ss); ss = fmaf(a.w, a.w, ss);
            }
        }
        dot = block_sum(dot, red);
        if (m == 0) ss = block_sum(ss, red);
        if (threadIdx.x == 0) {
            float* part = ws + ((size_t) t * kHcSplits + split) * kSlots;
            part[m] = dot;
            if (m == 0) part[kHcCoef] = ss;
            __threadfence();
            constexpr unsigned limit = kHcSplits * kHcCoef - 1;
            last = atomicInc(cnt + t, limit) == limit;
        }
        __syncthreads();
        if (!last) return;
        __threadfence();
    }
    if (threadIdx.x < 32) {   // mhc_coef_ernie_kernel
        const int lane = threadIdx.x;
        const float* w = ws + (size_t) t * kHcSplits * kSlots;
        float ss = 0.f;
        for (int s = 0; s < kHcSplits; ++s) ss += __ldcg(w + (size_t) s * kSlots + kHcCoef);
        const float inv_rms = 1.0f / (sqrtf(ss / (float) flat) + rms_eps);
        if (lane < kHcCoef) {
            float acc = 0.f;
            for (int s = 0; s < kHcSplits; ++s) acc += __ldcg(w + (size_t) s * kSlots + lane);
            mix[lane] = acc * inv_rms;
        }
        __syncwarp();
        float* out = coef + (size_t) t * kHcCoef;
        if (lane < 4) {
            cf[lane] = out[lane] = sigmoidf_ieee(mix[lane] * scale[0] + base[lane]) + hc_eps;
        } else if (lane < 8) {
            cf[lane] = out[lane] = sigmoidf_ieee(mix[lane] * scale[1] + base[lane]) * 2.0f;
        }
        const int r = (lane >> 2) & 3, c = lane & 3;
        const unsigned all = 0xffffffffu;
        float v = mix[8 + (lane & 15)] * scale[2] + base[8 + (lane & 15)];
        const auto row = [&](float y, int j) { return __shfl_sync(all, y, (lane & 16) | (r << 2) | j); };
        const auto col = [&](float y, int i) { return __shfl_sync(all, y, (lane & 16) | (i << 2) | c); };
        {
            const float mx = fmaxf(fmaxf(row(v, 0), row(v, 1)), fmaxf(row(v, 2), row(v, 3)));
            v = expf(v - mx);
            float s = 0.f;
            s += row(v, 0);
            s += row(v, 1);
            s += row(v, 2);
            s += row(v, 3);
            const float inv = 1.0f / s;
            v = v * inv + hc_eps;
        }
        {
            const float cs = col(v, 0) + col(v, 1) + col(v, 2) + col(v, 3) + hc_eps;
            v *= 1.0f / cs;
        }
        for (int it = 1; it < sinkhorn_iters; ++it) {
            const float rs = row(v, 0) + row(v, 1) + row(v, 2) + row(v, 3) + hc_eps;
            v *= 1.0f / rs;
            const float cs = col(v, 0) + col(v, 1) + col(v, 2) + col(v, 3) + hc_eps;
            v *= 1.0f / cs;
        }
        if (lane < 16) cf[8 + lane] = out[8 + lane] = v;
    }
    __syncthreads();
    // mhc_pre_kernel's sums for the columns this thread normalizes
    const float* xt = x + (size_t) t * flat;
    const int nv = n_embd / (4 * kNormThreads);
    float4 v[kNormVec];
    for (int c = 0; c < nv; ++c) {
        const int i = threadIdx.x + c * kNormThreads;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int s = 0; s < kHcMult; ++s) {
            const float4 xv = reinterpret_cast<const float4*>(xt + (size_t) s * n_embd)[i];
            acc.x = fmaf(cf[s], xv.x, acc.x); acc.y = fmaf(cf[s], xv.y, acc.y);
            acc.z = fmaf(cf[s], xv.z, acc.z); acc.w = fmaf(cf[s], xv.w, acc.w);
        }
        v[c] = acc;
    }
    norm_finish(v, n_embd, norm_w, norm_eps, x_norm + (size_t) t * n_embd,
                xq ? xq + (size_t) t * (n_embd / 32) : nullptr);
}

// rms_norm_rows (+ native_quantize_q8_1) of row blockIdx.x of x, or with `wts`, of weighted_sum_kernel's row (x then
// holds the row's top_k expert outputs).
__global__ void __launch_bounds__(kNormThreads) norm_q8_kernel(const float* x, const float* wts, int top_k,
                                                               const float* __restrict__ w, int cols, float eps,
                                                               float* out, Q81* xq) {
    bk::pdl_wait();
    const int t = blockIdx.x, nv = cols / (4 * kNormThreads);
    float4 v[kNormVec];
    for (int c = 0; c < nv; ++c) {
        const int i = threadIdx.x + c * kNormThreads;
        if (wts) {
            const float* wt = wts + (size_t) t * top_k;
            const float* eb = x + (size_t) t * top_k * cols + 4 * i;
            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int j = 0; j < top_k; ++j) {
                const float wj = wt[j];
                if (wj != 0.0f)
#pragma unroll
                    for (int k = 0; k < 4; ++k) a[k] = fmaf(wj, eb[(size_t) j * cols + k], a[k]);
            }
            v[c] = make_float4(a[0], a[1], a[2], a[3]);
        } else {
            v[c] = reinterpret_cast<const float4*>(x + (size_t) t * cols)[i];
        }
    }
    norm_finish(v, cols, w, eps, out ? out + (size_t) t * cols : nullptr, xq ? xq + (size_t) t * (cols / 32) : nullptr);
}

// The same kernel over the pair rows read through a device array of pointers (each device or mapped host memory):
// row t * top_k + j of `x` stands at rows[t * top_k + j], the weights and the sums being those of norm_q8_kernel.
__global__ void __launch_bounds__(kNormThreads) norm_q8_ptrs_kernel(const float* const* rows, const float* wts,
                                                                    int top_k, const float* __restrict__ w, int cols,
                                                                    float eps, float* out, Q81* xq) {
    bk::pdl_wait();
    const int t = blockIdx.x, nv = cols / (4 * kNormThreads);
    float4 v[kNormVec];
    for (int c = 0; c < nv; ++c) {
        const int i = threadIdx.x + c * kNormThreads;
        const float* wt = wts + (size_t) t * top_k;
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int j = 0; j < top_k; ++j) {
            const float wj = wt[j];
            if (wj != 0.0f) {
                const float4 e = reinterpret_cast<const float4*>(rows[(size_t) t * top_k + j])[i];
                a[0] = fmaf(wj, e.x, a[0]);
                a[1] = fmaf(wj, e.y, a[1]);
                a[2] = fmaf(wj, e.z, a[2]);
                a[3] = fmaf(wj, e.w, a[3]);
            }
        }
        v[c] = make_float4(a[0], a[1], a[2], a[3]);
    }
    norm_finish(v, cols, w, eps, out ? out + (size_t) t * cols : nullptr, xq ? xq + (size_t) t * (cols / 32) : nullptr);
}

// situ_glu_kernel + native_quantize_q8_1 of its n values (n a multiple of 32).
__global__ void situ_glu_q8_kernel(const float* gate, const float* up, int64_t n, float beta, float linear_beta, Q81* y) {
    bk::pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i], u = up[i];
    const float sg = __fmul_rn(beta * tanhf(g / beta), sigmoidf_ieee(g));
    const float su = linear_beta > 0.0f ? (linear_beta * tanhf(u / linear_beta)) : u;
    q8_store(__fmul_rn(sg, su), y, (size_t) i);
}

// hca_groups_merge_f32 ([G][T][gout] -> [T][G][gout]), sigmoid_gate_mul_kernel and native_quantize_q8_1 of the T rows
// of G * gout values (G = 1: the gate and the quantization alone).
__global__ void merge_gate_q8_kernel(const float* src, const float* gate, int n_tokens, int n_groups, int gout, Q81* y) {
    bk::pdl_wait();
    const int64_t e = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t row = (int64_t) n_groups * gout;
    if (e >= row * n_tokens) return;
    const int t = (int) (e / row), r = (int) (e % row), g = r / gout, c = r % gout;
    float z = src[((size_t) g * n_tokens + t) * gout + c];
    z *= sigmoidf_ieee(gate[e]);
    q8_store(z, y, (size_t) e);
}

}  // namespace

void mhc_pre_norm(const float* x, const float* hc_fn, const float* hc_scale, const float* hc_base, int n_tokens,
                  int n_embd, float rms_eps, float hc_eps, int sinkhorn_iters, const float* norm_w, float norm_eps,
                  float* workspace, unsigned* counters, float* coef, float* x_norm, void* xq, void* stream) {
    if (n_tokens <= 0) return;
    if ((kHcMult * n_embd) % (kHcSplits * 4) || n_embd % (4 * kNormThreads) || n_embd > 4 * kNormThreads * kNormVec ||
        sinkhorn_iters < 1)
        throw std::invalid_argument("ernie55 mhc_pre_norm: geometry");
    bk::launch_pdl(mhc_pre_norm_kernel, dim3(kHcSplits, kHcCoef, n_tokens), dim3(kThreads), 0, (cudaStream_t) stream, x,
                   hc_fn, hc_scale, hc_base, n_embd, rms_eps, hc_eps, sinkhorn_iters, norm_w, norm_eps, workspace,
                   counters, coef, x_norm, (Q81*) xq);
}

void rms_norm_q8(const float* x, const float* w, int n_tokens, int cols, float eps, float* out, void* xq, void* stream,
                 const float* wts, int top_k) {
    if (n_tokens <= 0) return;
    if (cols % (4 * kNormThreads) || cols > 4 * kNormThreads * kNormVec) throw std::invalid_argument("ernie55 rms_norm_q8: cols");
    bk::launch_pdl(norm_q8_kernel, dim3(n_tokens), dim3(kNormThreads), 0, (cudaStream_t) stream, x, wts, top_k, w, cols, eps, out,
                   (Q81*) xq);
}

void rms_norm_q8_ptrs(const float* const* rows, const float* w, int n_tokens, int cols, float eps, float* out, void* xq,
                      void* stream, const float* wts, int top_k) {
    if (n_tokens <= 0) return;
    if (cols % (4 * kNormThreads) || cols > 4 * kNormThreads * kNormVec || !wts || top_k <= 0)
        throw std::invalid_argument("ernie55 rms_norm_q8_ptrs: geometry");
    bk::launch_pdl(norm_q8_ptrs_kernel, dim3(n_tokens), dim3(kNormThreads), 0, (cudaStream_t) stream, rows, wts, top_k, w,
                   cols, eps, out, (Q81*) xq);
}

void situ_glu_q8(const float* gate, const float* up, int n_tokens, int n_ff, float beta, float linear_beta, void* xq,
                 void* stream) {
    const int64_t n = (int64_t) n_tokens * n_ff;
    if (n <= 0) return;
    if (n_ff % 32) throw std::invalid_argument("ernie55 situ_glu_q8: n_ff");
    bk::launch_pdl(situ_glu_q8_kernel, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (cudaStream_t) stream, gate, up, n,
                   beta, linear_beta, (Q81*) xq);
}

void merge_gate_q8(const float* src, const float* gate, int n_tokens, int n_groups, int gout, void* xq, void* stream) {
    const int64_t n = (int64_t) n_tokens * n_groups * gout;
    if (n <= 0) return;
    if (gout % 32) throw std::invalid_argument("ernie55 merge_gate_q8: gout");
    bk::launch_pdl(merge_gate_q8_kernel, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (cudaStream_t) stream, src, gate,
                   n_tokens, n_groups, gout, (Q81*) xq);
}

}  // namespace basalt::models::ernie55
