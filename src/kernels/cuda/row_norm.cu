// Row norms: a weighted RMSNorm over one fp32 row per block, and the same norm fused behind the
// hyper-connection collapse (hc_pre), so the collapsed row never makes a round trip through memory before it is
// normalised.
#include "basalt/kernels/row_norm.hpp"

#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_runtime.h>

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

// Stage: normalise the row held in v (this thread's float4 columns threadIdx.x + c*kThreads) and write it. The sum
// of squares runs warp then block in a fixed order.
__device__ __forceinline__ void rms_scale_store(float4 (&v)[kMaxVec], int n, const float* __restrict__ w, float eps,
                                                float* __restrict__ out, float* red) {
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
        if (i < n4) {
            // the weight row has no 16-byte alignment guarantee
            const float4 wv = make_float4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
            reinterpret_cast<float4*>(out)[i] =
                make_float4(v[c].x * scale * wv.x, v[c].y * scale * wv.y, v[c].z * scale * wv.z, v[c].w * scale * wv.w);
        }
    }
}

__global__ void __launch_bounds__(kThreads)
rms_norm_rows_kernel(const float* __restrict__ x, const float* __restrict__ w, int n, float eps,
                     float* __restrict__ out) {
    __shared__ float red[kThreads / 32];
    const int n4 = n >> 2;
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t) blockIdx.x * n);
    float4 v[kMaxVec];
#pragma unroll
    for (int c = 0; c < kMaxVec; ++c) {
        const int i = threadIdx.x + c * kThreads;
        if (i < n4) v[c] = xr[i];
    }
    rms_scale_store(v, n, w, eps, out + (size_t) blockIdx.x * n, red);
}

// Stage: collapse the four hyper-connection streams of one token with pre[0..3] (the arithmetic of hc_pre), store
// the collapsed row, and normalise it.
__global__ void __launch_bounds__(kThreads)
hc_pre_rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ pre, int pre_stride,
                       const float* __restrict__ w, int n, float eps, float* __restrict__ cur,
                       float* __restrict__ out) {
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
    rms_scale_store(v, n, w, eps, out + (size_t) t * n, red);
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

// The q8_1 block native_mmvq stores: the scale and the row's sum as fp16, then the codes.
struct Q81 {
    __half2 ds;
    signed char qs[32];
};
static_assert(sizeof(Q81) == 36, "a q8_1 block is 36 bytes");

// native_mmvq.cu is built with --use_fast_math, so its `xi / d` is a hardware approximation; dividing exactly
// here would put a code on the other side of a .5 tie in a handful of blocks per layer. The same instruction makes
// the fused store the reference kernel's bytes, ties included.
__device__ __forceinline__ float q8_div_ftz(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ int8_t q8_code(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(q8_div_ftz(xi, d));
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

__device__ __forceinline__ float q8_warp_max(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
    return x;
}

// The q8_1 blocks of a row this block just wrote, a warp a block of 32 in native_quantize_q8_1's layout and order.
__device__ __forceinline__ void q8_store_row(const float* __restrict__ row, Q81* __restrict__ qrow, int n) {
    const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
    for (int blk = warp; blk < n / 32; blk += kThreads / 32) {
        const float xi = row[blk * 32 + lane];
        const float amax = q8_warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
        const float d = q8_1_finite(q8_div_ftz(amax, 127.0f));   // the reference's division, see q8_div_ftz
        qrow[blk].qs[lane] = q8_code(xi, d, amax);
        if (lane == 0) qrow[blk].ds = q8_1_ds(d, sum);
    }
}

// rms_norm_rows (its own reduction and store, bit for bit) and then the q8_1 blocks of the row it just wrote, a warp a
// block of 32 in native_quantize_q8_1's layout and order.
__global__ void __launch_bounds__(kThreads)
rms_norm_rows_q8_1_kernel(const float* __restrict__ x, const float* __restrict__ w, int n, float eps,
                          float* __restrict__ out, Q81* __restrict__ out_q8) {
    __shared__ float red[kThreads / 32];
    const int n4 = n >> 2;
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t) blockIdx.x * n);
    float4 v[kMaxVec];
#pragma unroll
    for (int c = 0; c < kMaxVec; ++c) {
        const int i = threadIdx.x + c * kThreads;
        if (i < n4) v[c] = xr[i];
    }
    const float* row = out + (size_t) blockIdx.x * n;
    rms_scale_store(v, n, w, eps, out + (size_t) blockIdx.x * n, red);
    __syncthreads();   // the warps below read the row this block wrote
    q8_store_row(row, out_q8 + (size_t) blockIdx.x * (size_t) (n / 32), n);
}

// hc_pre_rms_norm (its own collapse and reduction, bit for bit) and then the q8_1 blocks of the row it writes.
__global__ void __launch_bounds__(kThreads)
hc_pre_rms_norm_q8_1_kernel(const float* __restrict__ x, const float* __restrict__ pre, int pre_stride,
                            const float* __restrict__ w, int n, float eps, float* __restrict__ cur,
                            float* __restrict__ out, Q81* __restrict__ out_q8) {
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
    const float* row = out + (size_t) t * n;
    rms_scale_store(v, n, w, eps, out + (size_t) t * n, red);
    __syncthreads();   // the warps below read the row this block wrote
    q8_store_row(row, out_q8 + (size_t) t * (size_t) (n / 32), n);
}

void check_geometry(int n) {
    if (n % 4 || n > 4 * kMaxVec * kThreads) throw std::invalid_argument("row norm: unsupported width");
}

}  // namespace

void rms_norm_rows(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* stream) {
    check_geometry(n);
    rms_norm_rows_kernel<<<n_tokens, kThreads, 0, (cudaStream_t) stream>>>(x, w, n, eps, out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void hc_pre_rms_norm(const float* x, const float* pre, int pre_stride, const float* w, int n_tokens, int n, float eps,
                     float* cur, float* out, void* stream) {
    check_geometry(n);
    hc_pre_rms_norm_kernel<<<n_tokens, kThreads, 0, (cudaStream_t) stream>>>(x, pre, pre_stride, w, n, eps, cur, out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void layernorm_affine_rows(const float* x, const float* w, const float* b, int n_tokens, int n, float eps, float* out,
                           void* stream) {
    if (n <= 0 || n > 4096) throw std::invalid_argument("layernorm: unsupported width");
    const int threads = 128, blocks = (n_tokens + threads - 1) / threads;
    layernorm_affine_rows_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(x, w, b, n_tokens, n, eps, out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void rms_norm_rows_q8_1(const float* x, const float* w, int n_tokens, int n, float eps, float* out, void* out_q8,
                        void* stream) {
    check_geometry(n);
    if ((n % 32) != 0) throw std::invalid_argument("row norm: the q8_1 blocks need a width of 32");
    rms_norm_rows_q8_1_kernel<<<n_tokens, kThreads, 0, (cudaStream_t) stream>>>(x, w, n, eps, out, (Q81*) out_q8);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void hc_pre_rms_norm_q8_1(const float* x, const float* pre, int pre_stride, const float* w, int n_tokens, int n,
                          float eps, float* cur, float* out, void* out_q8, void* stream) {
    check_geometry(n);
    if ((n % 32) != 0) throw std::invalid_argument("row norm: the q8_1 blocks need a width of 32");
    hc_pre_rms_norm_q8_1_kernel<<<n_tokens, kThreads, 0, (cudaStream_t) stream>>>(x, pre, pre_stride, w, n, eps, cur,
                                                                                  out, (Q81*) out_q8);
    if (!stream) cudaStreamSynchronize(nullptr);
}

}  // namespace basalt::kernels
