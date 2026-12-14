// src/models/ernie55/kernels/ops_mhc.cuh - the mHC kernels of ops.cu: the partial and coefficient passes, the prompt
// mixes, the contraction head, pre and post, and the stream broadcast.
#pragma once

#include "ops_common.cuh"

#include <cuda_runtime.h>

#include <cstddef>

namespace basalt::models::ernie55 {
namespace {

// ---- mHC kernels ----------------------------------------------------------------------------------------------

__global__ void mhc_partial_kernel(const float* __restrict__ x, const float* __restrict__ fn, int flat, int n_mix,
                                   float* __restrict__ ws) {
    bk::pdl_wait();
    __shared__ float red[kThreads / 32];
    const int split = blockIdx.x, mix = blockIdx.y, t = blockIdx.z;
    const int len = flat / kHcSplits, base = split * len;
    const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * flat + base);
    const float4* wv = reinterpret_cast<const float4*>(fn + (size_t) mix * flat + base);
    float dot = 0.f, ss = 0.f;
    for (int i = threadIdx.x; i < len / 4; i += kThreads) {
        const float4 a = xv[i], w = wv[i];
        dot = fmaf(a.x, w.x, dot); dot = fmaf(a.y, w.y, dot);
        dot = fmaf(a.z, w.z, dot); dot = fmaf(a.w, w.w, dot);
        if (mix == 0) {
            ss = fmaf(a.x, a.x, ss); ss = fmaf(a.y, a.y, ss);
            ss = fmaf(a.z, a.z, ss); ss = fmaf(a.w, a.w, ss);
        }
    }
    dot = block_sum(dot, red);
    if (mix == 0) ss = block_sum(ss, red);
    if (threadIdx.x == 0) {
        float* part = ws + ((size_t) t * kHcSplits + split) * (n_mix + 1);
        part[mix] = dot;
        if (mix == 0) part[n_mix] = ss;
    }
}

// One warp per token: computes ERNIE 5.5 mHC coefficients with RMS = 1 / (sqrt(mean) + rms_eps).
// Output layout per token (24 floats): [pre(0..3), post(4..7), comb(8..23)] where comb[d*4 + s] is row d, col s.
__global__ void mhc_coef_ernie_kernel(const float* __restrict__ ws, const float* __restrict__ scale,
                                      const float* __restrict__ base, int flat, float rms_eps, float hc_eps,
                                      int sinkhorn_iters, float* __restrict__ coef) {
    bk::pdl_wait();
    const int t = blockIdx.x, lane = threadIdx.x & 31;
    const float* w = ws + (size_t) t * kHcSplits * kSlots;
    float ss = 0.f;
    for (int s = 0; s < kHcSplits; ++s) ss += w[(size_t) s * kSlots + kHcCoef];
    // ERNIE 5.5 exact RMS factor: eps outside sqrt
    const float inv_rms = 1.0f / (sqrtf(ss / (float) flat) + rms_eps);

    __shared__ float mix[kHcCoef];
    if (lane < kHcCoef) {
        float acc = 0.f;
        for (int s = 0; s < kHcSplits; ++s) acc += w[(size_t) s * kSlots + lane];
        mix[lane] = acc * inv_rms;
    }
    __syncwarp();

    float* out = coef + (size_t) t * kHcCoef;
    if (lane < 4) {
        out[lane] = sigmoidf_ieee(mix[lane] * scale[0] + base[lane]) + hc_eps;
    } else if (lane < 8) {
        out[lane] = sigmoidf_ieee(mix[lane] * scale[1] + base[lane]) * 2.0f;
    }

    // Sinkhorn-Knopp on 4x4 matrix comb[d, s] = mix[8 + d*4 + s] * scale[2] + base[8 + d*4 + s]: lane d*4 + s holds
    // comb[d, s] and every sum adds its four terms in the order a serial pass would, so the bits are a serial pass's
    const int r = (lane >> 2) & 3, c = lane & 3;
    const unsigned all = 0xffffffffu;
    float v = mix[8 + (lane & 15)] * scale[2] + base[8 + (lane & 15)];
    const auto row = [&](float x, int j) { return __shfl_sync(all, x, (lane & 16) | (r << 2) | j); };
    const auto col = [&](float x, int i) { return __shfl_sync(all, x, (lane & 16) | (i << 2) | c); };
    {   // row softmax + hc_eps
        const float m = fmaxf(fmaxf(row(v, 0), row(v, 1)), fmaxf(row(v, 2), row(v, 3)));
        v = expf(v - m);
        float s = 0.f;
        s += row(v, 0);
        s += row(v, 1);
        s += row(v, 2);
        s += row(v, 3);
        const float inv = 1.0f / s;
        v = v * inv + hc_eps;
    }
    {   // first column normalization
        const float cs = col(v, 0) + col(v, 1) + col(v, 2) + col(v, 3) + hc_eps;
        v *= 1.0f / cs;
    }
    for (int it = 1; it < sinkhorn_iters; ++it) {   // the remaining iterations: row norm then column norm
        const float rs = row(v, 0) + row(v, 1) + row(v, 2) + row(v, 3) + hc_eps;
        v *= 1.0f / rs;
        const float cs = col(v, 0) + col(v, 1) + col(v, 2) + col(v, 3) + hc_eps;
        v *= 1.0f / cs;
    }
    if (lane < 16) out[8 + lane] = v;
}

// Single-pass prefill mHC mixes: 1 CTA (8 warps = 256 threads) processes up to 8 tokens simultaneously, reading x
// ONCE from VRAM (instead of 24x in mhc_partial_kernel) and hc_fn ONCE per 8 tokens from L2, then computing the exact
// ERNIE RMS + Sinkhorn-Knopp coefficients in-register without touching workspace memory.
__global__ void __launch_bounds__(256) mhc_mixes_prefill_kernel(const float* __restrict__ x,
                                                                const float* __restrict__ fn,
                                                                const float* __restrict__ scale,
                                                                const float* __restrict__ base, int n_tokens, int flat,
                                                                float rms_eps, float hc_eps, int sinkhorn_iters,
                                                                float* __restrict__ coef) {
    constexpr int kBT = 8;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int t0 = blockIdx.x * kBT;
    const int bt_n = min(kBT, n_tokens - t0);
    const int n4 = flat >> 2;

    __shared__ float4 sm_x[kBT][64];
    __shared__ float sm_dot[kBT][kHcCoef];
    __shared__ float sm_ss[kBT];

    float dot[3][kBT];
#pragma unroll
    for (int j = 0; j < 3; ++j)
#pragma unroll
        for (int b = 0; b < kBT; ++b) dot[j][b] = 0.0f;
    float ss_acc = 0.0f;

    const float4* x_w = (wid < bt_n) ? reinterpret_cast<const float4*>(x + (size_t) (t0 + wid) * flat) : nullptr;
    const float4* fn0 = reinterpret_cast<const float4*>(fn + (size_t) (wid * 3 + 0) * flat);
    const float4* fn1 = reinterpret_cast<const float4*>(fn + (size_t) (wid * 3 + 1) * flat);
    const float4* fn2 = reinterpret_cast<const float4*>(fn + (size_t) (wid * 3 + 2) * flat);

    for (int k4 = 0; k4 < n4; k4 += 64) {
        if (x_w) {
            const float4 a0 = x_w[k4 + lane];
            const float4 a1 = x_w[k4 + lane + 32];
            sm_x[wid][lane] = a0;
            sm_x[wid][lane + 32] = a1;
            ss_acc = fmaf(a0.x, a0.x, ss_acc); ss_acc = fmaf(a0.y, a0.y, ss_acc);
            ss_acc = fmaf(a0.z, a0.z, ss_acc); ss_acc = fmaf(a0.w, a0.w, ss_acc);
            ss_acc = fmaf(a1.x, a1.x, ss_acc); ss_acc = fmaf(a1.y, a1.y, ss_acc);
            ss_acc = fmaf(a1.z, a1.z, ss_acc); ss_acc = fmaf(a1.w, a1.w, ss_acc);
        } else {
            sm_x[wid][lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sm_x[wid][lane + 32] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();

        const float4 w0a = fn0[k4 + lane], w0b = fn0[k4 + lane + 32];
        const float4 w1a = fn1[k4 + lane], w1b = fn1[k4 + lane + 32];
        const float4 w2a = fn2[k4 + lane], w2b = fn2[k4 + lane + 32];
#pragma unroll
        for (int b = 0; b < kBT; ++b) {
            const float4 xa = sm_x[b][lane];
            const float4 xb = sm_x[b][lane + 32];
            dot[0][b] = fmaf(xa.x, w0a.x, dot[0][b]); dot[0][b] = fmaf(xa.y, w0a.y, dot[0][b]);
            dot[0][b] = fmaf(xa.z, w0a.z, dot[0][b]); dot[0][b] = fmaf(xa.w, w0a.w, dot[0][b]);
            dot[0][b] = fmaf(xb.x, w0b.x, dot[0][b]); dot[0][b] = fmaf(xb.y, w0b.y, dot[0][b]);
            dot[0][b] = fmaf(xb.z, w0b.z, dot[0][b]); dot[0][b] = fmaf(xb.w, w0b.w, dot[0][b]);

            dot[1][b] = fmaf(xa.x, w1a.x, dot[1][b]); dot[1][b] = fmaf(xa.y, w1a.y, dot[1][b]);
            dot[1][b] = fmaf(xa.z, w1a.z, dot[1][b]); dot[1][b] = fmaf(xa.w, w1a.w, dot[1][b]);
            dot[1][b] = fmaf(xb.x, w1b.x, dot[1][b]); dot[1][b] = fmaf(xb.y, w1b.y, dot[1][b]);
            dot[1][b] = fmaf(xb.z, w1b.z, dot[1][b]); dot[1][b] = fmaf(xb.w, w1b.w, dot[1][b]);

            dot[2][b] = fmaf(xa.x, w2a.x, dot[2][b]); dot[2][b] = fmaf(xa.y, w2a.y, dot[2][b]);
            dot[2][b] = fmaf(xa.z, w2a.z, dot[2][b]); dot[2][b] = fmaf(xa.w, w2a.w, dot[2][b]);
            dot[2][b] = fmaf(xb.x, w2b.x, dot[2][b]); dot[2][b] = fmaf(xb.y, w2b.y, dot[2][b]);
            dot[2][b] = fmaf(xb.z, w2b.z, dot[2][b]); dot[2][b] = fmaf(xb.w, w2b.w, dot[2][b]);
        }
        __syncthreads();
    }

    ss_acc = warp_sum(ss_acc);
    if (lane == 0) sm_ss[wid] = ss_acc;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
#pragma unroll
        for (int b = 0; b < kBT; ++b) {
            const float s = warp_sum(dot[j][b]);
            if (lane == 0) sm_dot[b][wid * 3 + j] = s;
        }
    }
    __syncthreads();

    if (wid >= bt_n) return;
    const float inv_rms = 1.0f / (sqrtf(sm_ss[wid] / (float) flat) + rms_eps);
    const float mix_val = (lane < kHcCoef) ? (sm_dot[wid][lane] * inv_rms) : 0.0f;
    float* out = coef + (size_t) (t0 + wid) * kHcCoef;
    if (lane < 4) {
        out[lane] = sigmoidf_ieee(mix_val * scale[0] + base[lane]) + hc_eps;
    } else if (lane < 8) {
        out[lane] = sigmoidf_ieee(mix_val * scale[1] + base[lane]) * 2.0f;
    }
    const int r = (lane >> 2) & 3, c = lane & 3;
    const unsigned all = 0xffffffffu;
    const float m_comb = sm_dot[wid][8 + (lane & 15)] * inv_rms;
    float v = m_comb * scale[2] + base[8 + (lane & 15)];
    const auto row = [&](float x_, int j) { return __shfl_sync(all, x_, (lane & 16) | (r << 2) | j); };
    const auto col = [&](float x_, int i) { return __shfl_sync(all, x_, (lane & 16) | (i << 2) | c); };
    {
        const float m = fmaxf(fmaxf(row(v, 0), row(v, 1)), fmaxf(row(v, 2), row(v, 3)));
        v = expf(v - m);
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
    if (lane < 16) out[8 + lane] = v;
}

__global__ void mhc_contract_coef_kernel(const float* __restrict__ ws, const float* __restrict__ scale,
                                         const float* __restrict__ base, int flat, float rms_eps, float hc_eps,
                                         float* __restrict__ coef4) {
    bk::pdl_wait();
    const int t = blockIdx.x, lane = threadIdx.x & 31;
    const float* w = ws + (size_t) t * kHcSplits * 5;
    float ss = 0.f;
    for (int s = 0; s < kHcSplits; ++s) ss += w[(size_t) s * 5 + 4];
    const float inv_rms = 1.0f / (sqrtf(ss / (float) flat) + rms_eps);
    if (lane < 4) {
        float acc = 0.f;
        for (int s = 0; s < kHcSplits; ++s) acc += w[(size_t) s * 5 + lane];
        coef4[(size_t) t * 4 + lane] = sigmoidf_ieee((acc * inv_rms) * scale[0] + base[lane]) + hc_eps;
    }
}

__global__ void mhc_pre_kernel(const float* __restrict__ x, const float* __restrict__ coef, int coef_stride,
                               int n_embd, float* __restrict__ out) {
    bk::pdl_wait();
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n_embd >> 2;
    if (i >= n4) return;
    const float* p = coef + (size_t) t * coef_stride;
    const float4* xt = reinterpret_cast<const float4*>(x + (size_t) t * kHcMult * n_embd);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) {
        const float w = p[s];
        const float4 v = xt[(size_t) s * n4 + i];
        acc.x = fmaf(w, v.x, acc.x); acc.y = fmaf(w, v.y, acc.y);
        acc.z = fmaf(w, v.z, acc.z); acc.w = fmaf(w, v.w, acc.w);
    }
    reinterpret_cast<float4*>(out + (size_t) t * n_embd)[i] = acc;
}

// f2 (optional): f + f2 is the sublayer's output (add_f32's sum, then the update)
__global__ void mhc_post_kernel(const float* f, const float* f2, const float* x, const float* coef, int coef_stride,
                                int n_embd, float* out) {
    bk::pdl_wait();
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n_embd >> 2;
    if (i >= n4) return;
    const float* cf = coef + (size_t) t * coef_stride;
    float4 fv = reinterpret_cast<const float4*>(f + (size_t) t * n_embd)[i];
    if (f2) {
        const float4 g = reinterpret_cast<const float4*>(f2 + (size_t) t * n_embd)[i];
        fv.x += g.x; fv.y += g.y; fv.z += g.z; fv.w += g.w;
    }
    const float4* xt = reinterpret_cast<const float4*>(x + (size_t) t * kHcMult * n_embd);
    float4 xs[kHcMult];
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) xs[s] = xt[(size_t) s * n4 + i];
    float4* ot = reinterpret_cast<float4*>(out + (size_t) t * kHcMult * n_embd);
#pragma unroll
    for (int d = 0; d < kHcMult; ++d) {
        const float post = cf[4 + d];
        float4 o = make_float4(fv.x * post, fv.y * post, fv.z * post, fv.w * post);
#pragma unroll
        for (int s = 0; s < kHcMult; ++s) {
            // vLLM mhc_post_torch: out[d] = post[d] * f + sum_s comb[s, d] * x[s]
            const float c = cf[8 + s * 4 + d];
            o.x = fmaf(xs[s].x, c, o.x); o.y = fmaf(xs[s].y, c, o.y);
            o.z = fmaf(xs[s].z, c, o.z); o.w = fmaf(xs[s].w, c, o.w);
        }
        ot[(size_t) d * n4 + i] = o;
    }
}

__global__ void broadcast_streams_kernel(const float* __restrict__ x, int n_embd, float* __restrict__ out) {
    bk::pdl_wait();
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const float v = x[(size_t) t * n_embd + i];
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) out[((size_t) t * kHcMult + s) * n_embd + i] = v;
}

}  // namespace
}  // namespace basalt::models::ernie55
