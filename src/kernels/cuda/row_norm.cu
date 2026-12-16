// Row norms: a weighted RMSNorm over one fp32 row per block, and the same norm fused behind the
// hyper-connection collapse (hc_pre), so the collapsed row never makes a round trip through memory before it is
// normalised.
#include "basalt/kernels/row_norm.hpp"

#include "basalt/kernels/mhc.hpp"

#include "basalt/kernels/q8_1_fm.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxVec = 8;    // float4 per thread: n <= 4 * kMaxVec * kThreads

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Stage: one thread's float4 of a normed row into its q8_1 block, with native_quantize_q8_1_kernel's bits. Eight lanes
// hold a block; the sum runs that kernel's 32-lane butterfly (lanes 16, 8, 4 apart are float4s 4, 2, 1 apart, then
// values 2 and 1 apart inside the float4). Every lane calls it (a whole block of eight is valid or none is).
__device__ __forceinline__ void q8_1_store4(float4 o, bool valid, int i, Q81Fm* __restrict__ y) {
    float am = fm_max(fm_max(fm_abs(o.x), fm_abs(o.y)), fm_max(fm_abs(o.z), fm_abs(o.w)));
    float s0 = o.x, s1 = o.y, s2 = o.z, s3 = o.w;
#pragma unroll
    for (int m = 4; m; m >>= 1) {
        am = fm_max(am, __shfl_xor_sync(0xffffffffu, am, m));
        s0 = fm_add(s0, __shfl_xor_sync(0xffffffffu, s0, m));
        s1 = fm_add(s1, __shfl_xor_sync(0xffffffffu, s1, m));
        s2 = fm_add(s2, __shfl_xor_sync(0xffffffffu, s2, m));
        s3 = fm_add(s3, __shfl_xor_sync(0xffffffffu, s3, m));
    }
    if (!valid) return;
    const float sum = fm_add(fm_add(s0, s2), fm_add(s1, s3));
    const float d = q8_1_finite(fm_div(am, 127.0f));
    char4 q;
    q.x = q8_1_code_fm(o.x, d, am); q.y = q8_1_code_fm(o.y, d, am);
    q.z = q8_1_code_fm(o.z, d, am); q.w = q8_1_code_fm(o.w, d, am);
    Q81Fm& b = y[i >> 3];
    *reinterpret_cast<char4*>(b.qs + 4 * (i & 7)) = q;
    if ((i & 7) == 0) b.ds = q8_1_ds(d, sum);
}

// Stage: normalise the row held in v (this thread's float4 columns threadIdx.x + c*kThreads) and write it. The sum
// of squares runs warp then block in a fixed order.
__device__ __forceinline__ void rms_scale_store(float4 (&v)[kMaxVec], int n, const float* __restrict__ w, float eps,
                                                float* __restrict__ out, float* red, Q81Fm* __restrict__ q8) {
    const int n4 = n >> 2;
    float ss = 0.f;
#pragma unroll
    for (int c = 0; c < kMaxVec; ++c) {
        if (threadIdx.x + c * kThreads < n4) {
            ss = fmaf(v[c].x, v[c].x, ss);
            ss = fmaf(v[c].y, v[c].y, ss);
            ss = fmaf(v[c].z, v[c].z, ss);
            ss = fmaf(v[c].w, v[c].w, ss);
        }
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) t += red[i];
    const float scale = rsqrtf(t / (float) n + eps);
#pragma unroll
    for (int c = 0; c < kMaxVec; ++c) {
        const int i = threadIdx.x + c * kThreads;
        float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i < n4) {
            // the weight row has no 16-byte alignment guarantee
            const float4 wv = make_float4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
            o = make_float4(v[c].x * scale * wv.x, v[c].y * scale * wv.y, v[c].z * scale * wv.z, v[c].w * scale * wv.w);
            reinterpret_cast<float4*>(out)[i] = o;
        }
        if (q8 && c * kThreads < n4) q8_1_store4(o, i < n4, i, q8);
    }
}

__global__ void __launch_bounds__(kThreads)
rms_norm_rows_kernel(const float* __restrict__ x, const float* __restrict__ w, int n, float eps,
                     float* __restrict__ out, Q81Fm* __restrict__ q8) {
    __shared__ float red[kThreads / 32];
    const int n4 = n >> 2;
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t) blockIdx.x * n);
    float4 v[kMaxVec];
#pragma unroll
    for (int c = 0; c < kMaxVec; ++c) {
        const int i = threadIdx.x + c * kThreads;
        if (i < n4) v[c] = xr[i];
    }
    rms_scale_store(v, n, w, eps, out + (size_t) blockIdx.x * n, red, q8 ? q8 + (size_t) blockIdx.x * (n / 32) : nullptr);
}

// Stage: collapse the four hyper-connection streams of one token with pre[0..3] (the arithmetic of hc_pre), store
// the collapsed row, and normalise it.
__global__ void __launch_bounds__(kThreads)
hc_pre_rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ pre, int pre_stride,
                       const float* __restrict__ w, int n, float eps, float* __restrict__ cur,
                       float* __restrict__ out, Q81Fm* __restrict__ q8) {
    __shared__ float red[kThreads / 32];
    const int t = blockIdx.x, n4 = n >> 2;
    float p[kHcMult];
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) p[s] = pre[(size_t) t * pre_stride + s];
    const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * kHcMult * n);
    float4 v[kMaxVec];
#pragma unroll
    for (int c = 0; c < kMaxVec; ++c) {
        const int i = threadIdx.x + c * kThreads;
        if (i < n4) {
            float4 acc = xv[i];
            acc.x *= p[0]; acc.y *= p[0]; acc.z *= p[0]; acc.w *= p[0];
#pragma unroll
            for (int s = 1; s < kHcMult; ++s) {
                const float4 q = xv[(size_t) s * n4 + i];
                acc.x = fmaf(q.x, p[s], acc.x); acc.y = fmaf(q.y, p[s], acc.y);
                acc.z = fmaf(q.z, p[s], acc.z); acc.w = fmaf(q.w, p[s], acc.w);
            }
            v[c] = acc;
            reinterpret_cast<float4*>(cur + (size_t) t * n)[i] = acc;
        }
    }
    rms_scale_store(v, n, w, eps, out + (size_t) t * n, red, q8 ? q8 + (size_t) t * (n / 32) : nullptr);
}

// One thread a row, in double and in index order: the arithmetic of the host loop this replaced, term for term.
__global__ void layernorm_affine_rows_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                            const float* __restrict__ b, int n_tokens, int n, float eps,
                                            float* __restrict__ out) {
    const int t = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (t >= n_tokens) return;
    const float* r = x + (size_t) t * n;
    float* d = out + (size_t) t * n;
    double mean = 0;
    for (int i = 0; i < n; ++i) mean += r[i];
    mean /= n;
    double var = 0;
    for (int i = 0; i < n; ++i) {
        const double dv = (double) r[i] - mean;
        var += dv * dv;
    }
    var /= n;
    const double inv = 1.0 / sqrt(var + (double) eps);
    for (int i = 0; i < n; ++i) d[i] = (float) (((double) r[i] - mean) * inv * (double) w[i] + (double) b[i]);
}

void check_geometry(int n, const void* q8) {
    if (n % 4 || n > 4 * kMaxVec * kThreads) throw std::invalid_argument("row norm: unsupported width");
    if (q8 && n % 32) throw std::invalid_argument("row norm: q8_1 rows need a width that is a multiple of 32");
}

}  // namespace

void rms_norm_rows(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream, void* q8) {
    check_geometry(n, q8);
    rms_norm_rows_kernel<<<n_tokens, kThreads, 0, (cudaStream_t) stream>>>(x, w, n, eps, out, (Q81Fm*) q8);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void hc_pre_rms_norm(const float* x, const float* pre, int pre_stride, const float* w, int n_tokens, int n, float eps,
                     float* cur, float* out, void* stream, void* q8) {
    check_geometry(n, q8);
    hc_pre_rms_norm_kernel<<<n_tokens, kThreads, 0, (cudaStream_t) stream>>>(x, pre, pre_stride, w, n, eps, cur, out,
                                                                            (Q81Fm*) q8);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void layernorm_affine_rows(const float* x, const float* w, const float* b, int n_tokens, int n, float eps, float* out,
                           void* stream) {
    if (n <= 0 || n > 4096) throw std::invalid_argument("layernorm: unsupported width");
    const int threads = 128, blocks = (n_tokens + threads - 1) / threads;
    layernorm_affine_rows_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(x, w, b, n_tokens, n, eps, out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

}  // namespace basalt::kernels
