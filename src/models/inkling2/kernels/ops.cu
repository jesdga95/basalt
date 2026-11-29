// src/models/inkling2/kernels/ops.cu - Inkling 2's block-residual mixes, loop-controller glue, attention preparation
// (short convolutions, clips, cache writes), output gate, post-sublayer convolutions, expert plan and sum, and softcap.
#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/expert_plan.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "prep.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>

namespace basalt::models::inkling2 {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;
constexpr int kPerThread = kWidth / kThreads;   // 9
static_assert(kWidth % kThreads == 0, "the width splits evenly over a block");

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}
__device__ __forceinline__ void int8_scales(const float (&v)[4], float f, int lane, float (&scale)[2]) {
    float a = 0.f;
#pragma unroll
    for (int u = 0; u < 4; ++u) a = fmaxf(a, fabsf(v[u] * f));
#pragma unroll
    for (int m = 8; m; m >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, m));
    scale[lane >> 4] = __half2float(__float2half_rn(a / 127.f));
}

// Sums of N values per thread over a block of kThreads, in a fixed order; every thread gets the N results.
template <int N>
__device__ __forceinline__ void block_sums(float (&v)[N], float* red) {
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = warp_sum(v[i]);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0)
#pragma unroll
        for (int i = 0; i < N; ++i) red[i * (kThreads / 32) + w] = v[i];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < kThreads / 32; ++j) s += red[i * (kThreads / 32) + j];
        v[i] = s;
    }
    __syncthreads();
}

__device__ __forceinline__ float sigmoidf_(float v) { return 1.f / (1.f + expf(-v)); }

// ---- block residuals ---------------------------------------------------------------------------------------------------

constexpr int kMixThreads = 192;
constexpr int kMixVecs = kWidth / (4 * kMixThreads);   // 3 float4s (12 floats) per thread
static_assert(kWidth == 4 * kMixThreads * kMixVecs, "kWidth splits into float4s over kMixThreads");

template <int N>
__device__ __forceinline__ void block_sums_mix(float (&v)[N], float* red) {
    constexpr int kW = kMixThreads / 32;
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = warp_sum(v[i]);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0)
#pragma unroll
        for (int i = 0; i < N; ++i) red[i * kW + w] = v[i];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < kW; ++j) s += red[i * kW + j];
        v[i] = s;
    }
    __syncthreads();
}

template <int NQ>
__global__ void __launch_bounds__(kMixThreads) attnres_mix_kernel(MixStates st, const float* __restrict__ queries, float eps,
                                                                  float* __restrict__ out, int64_t out_stride) {
    __shared__ float red[kMaxMix * (NQ + 1) * (kMixThreads / 32)];
    const int r = blockIdx.x, n = st.n;
    float4 qv[NQ][kMixVecs];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const float4* qp = reinterpret_cast<const float4*>(queries + (size_t) q * kWidth);
#pragma unroll
        for (int j = 0; j < kMixVecs; ++j) qv[q][j] = qp[threadIdx.x + j * kMixThreads];
    }
    float4 v[kMaxMix][kMixVecs];
    float part[kMaxMix * (NQ + 1)];
#pragma unroll
    for (int i = 0; i < kMaxMix * (NQ + 1); ++i) part[i] = 0.f;
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i) {
        if (i >= n) break;
        const float4* sp = reinterpret_cast<const float4*>(st.s[i] + (size_t) r * kWidth);
#pragma unroll
        for (int j = 0; j < kMixVecs; ++j) {
            const float4 x = sp[threadIdx.x + j * kMixThreads];
            v[i][j] = x;
            float s = part[i * (NQ + 1)];
            s = fmaf(x.x, x.x, s);
            s = fmaf(x.y, x.y, s);
            s = fmaf(x.z, x.z, s);
            s = fmaf(x.w, x.w, s);
            part[i * (NQ + 1)] = s;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                float d = part[i * (NQ + 1) + 1 + q];
                d = fmaf(qv[q][j].x, x.x, d);
                d = fmaf(qv[q][j].y, x.y, d);
                d = fmaf(qv[q][j].z, x.z, d);
                d = fmaf(qv[q][j].w, x.w, d);
                part[i * (NQ + 1) + 1 + q] = d;
            }
        }
    }
    block_sums_mix<kMaxMix * (NQ + 1)>(part, red);
    float inv[kMaxMix];
#pragma unroll
    for (int i = 0; i < kMaxMix; ++i) inv[i] = i < n ? rsqrtf(part[i * (NQ + 1)] / (float) kWidth + eps) : 0.f;
    const float scale = rsqrtf((float) kWidth);
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float sc[kMaxMix], m = -INFINITY;
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) {
            sc[i] = i < n ? part[i * (NQ + 1) + 1 + q] * inv[i] * scale : -INFINITY;
            m = fmaxf(m, sc[i]);
        }
        float den = 0.f;
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) {
            sc[i] = i < n ? expf(sc[i] - m) : 0.f;
            den += sc[i];
        }
        const float inv_den = 1.f / den;
        float w[kMaxMix];
#pragma unroll
        for (int i = 0; i < kMaxMix; ++i) w[i] = i < n ? (sc[i] * inv_den) * inv[i] : 0.f;
        float4* o = reinterpret_cast<float4*>(out + (size_t) q * out_stride + (size_t) r * kWidth);
#pragma unroll
        for (int j = 0; j < kMixVecs; ++j) {
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int i = 0; i < kMaxMix; ++i)
                if (i < n) {
                    acc.x = fmaf(w[i], v[i][j].x, acc.x);
                    acc.y = fmaf(w[i], v[i][j].y, acc.y);
                    acc.z = fmaf(w[i], v[i][j].z, acc.z);
                    acc.w = fmaf(w[i], v[i][j].w, acc.w);
                }
            o[threadIdx.x + j * kMixThreads] = acc;
        }
    }
}

// ---- loop controllers --------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads) ctrl_pair_norm_kernel(const float* __restrict__ dest, const float* __restrict__ msg,
                                                                  float* __restrict__ pair) {
    __shared__ float red[2 * (kThreads / 32)];
    const int r = blockIdx.x;
    float a[kPerThread], b[kPerThread], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const int c = threadIdx.x + j * kThreads;
        a[j] = dest[(size_t) r * kWidth + c];
        b[j] = msg[(size_t) r * kWidth + c];
        ss[0] = fmaf(a[j], a[j], ss[0]);
        ss[1] = fmaf(b[j], b[j], ss[1]);
    }
    block_sums<2>(ss, red);
    const float ia = rsqrtf(ss[0] / (float) kWidth + 1e-6f), ib = rsqrtf(ss[1] / (float) kWidth + 1e-6f);
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const int c = threadIdx.x + j * kThreads;
        pair[(size_t) r * 2 * kWidth + c] = a[j] * ia;
        pair[(size_t) r * 2 * kWidth + kWidth + c] = b[j] * ib;
    }
}

__global__ void ctrl_blend_kernel(const float* __restrict__ dest, const float* __restrict__ msg, const float* __restrict__ gf,
                                  int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int r = i / kWidth, c = i - r * kWidth;
    const float g = tanhf(gf[(size_t) r * 2 * kWidth + c]), f = tanhf(gf[(size_t) r * 2 * kWidth + kWidth + c]);
    out[i] = (1.f - f) * dest[i] + g * msg[i];
}

// ---- attention preparation ---------------------------------------------------------------------------------------------

__device__ __forceinline__ float tau_of(int p, float floor_, float alpha) {
    return 1.f + alpha * logf(fmaxf((float) (p + 1) / floor_, 1.f));
}

// Four contiguous convolution input channels c..c+3 at position pos[r] - j: window row, ring, or zero before 0.
__device__ __forceinline__ float4 conv_in4(const float* __restrict__ y, int ld, const float* __restrict__ ring,
                                           int ring_w, const int32_t* __restrict__ pos, int r, int j, int c) {
    if (r - j >= 0) return *reinterpret_cast<const float4*>(y + (size_t) (r - j) * ld + c);
    const int p = pos[r] - j;
    if (p < 0) return make_float4(0.f, 0.f, 0.f, 0.f);
    return *reinterpret_cast<const float4*>(ring + (size_t) (p % kConvRing) * ring_w + c);
}

__device__ __forceinline__ void store_kv4(void* cache, bool fp8, size_t idx, float v0, float v1, float v2, float v3) {
    if (fp8) {
        __nv_fp8_e4m3 q0(v0), q1(v1), q2(v2), q3(v3);
        const uint32_t packed = (uint32_t) *reinterpret_cast<uint8_t*>(&q0) |
                                ((uint32_t) *reinterpret_cast<uint8_t*>(&q1) << 8) |
                                ((uint32_t) *reinterpret_cast<uint8_t*>(&q2) << 16) |
                                ((uint32_t) *reinterpret_cast<uint8_t*>(&q3) << 24);
        *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(cache) + idx) = packed;
    } else {
        const __half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(static_cast<__half*>(cache) + idx) = u;
    }
}

__device__ __forceinline__ void store_kv(void* row, bool fp8, bool int8, size_t idx, float v, const float (&scale)[2], int lane) {
    if (int8) {
        const int group = (int) idx / 64;
        const float s = scale[group];
        const int q = s > 0.f ? max(-127, min(127, __float2int_rn(v / s))) : 0;
        static_cast<int8_t*>(row)[idx] = (int8_t) q;
        if (lane == group * 16)
            reinterpret_cast<__half*>(static_cast<uint8_t*>(row) + kHeadDim)[group] = __float2half_rn(s);
        if (idx == kHeadDim - 1)   // the last channel writes the row padding as zeros
            for (int b = kHeadDim + 4; b < kKvInt8RowBytes; b += 4) *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(row) + b) = 0u;
    } else if (fp8) {
        __nv_fp8_e4m3 q(v);
        static_cast<uint8_t*>(row)[idx] = *reinterpret_cast<uint8_t*>(&q);
    } else {
        static_cast<__half*>(row)[idx] = __float2half_rn(v);
    }
}

// A block per row: warp w holds kv head w's 128 key and value channels (4 a lane), then three query heads and their
// relative states.
__global__ void __launch_bounds__(kThreads) attn_prepare_kernel(AttnPrep a) {
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* yq = a.yq + (size_t) r * a.ldq;
    const int p = a.pos[r];
    const float inv_k = a.full ? (1.f / 3.f) : rsqrtf((float) kConv + 1.f);
    const float tau = a.full ? tau_of(p, a.log_floor, a.log_alpha) : 1.f;
    // keys and values
#pragma unroll
    for (int which = 0; which < 2; ++which) {
        const float* yall = which ? a.yv : a.yk;
        const int64_t ld = which ? a.ldv : a.ldk;
        const float* y = yall + (size_t) r * ld;
        const float* taps = which ? a.v_conv : a.k_conv;
        const float* ring = which ? a.v_ring : a.k_ring;
        const int c0 = w * kHeadDim + lane * 4;
        const float4 tp0 = *reinterpret_cast<const float4*>(taps + (c0 + 0) * kConv);
        const float4 tp1 = *reinterpret_cast<const float4*>(taps + (c0 + 1) * kConv);
        const float4 tp2 = *reinterpret_cast<const float4*>(taps + (c0 + 2) * kConv);
        const float4 tp3 = *reinterpret_cast<const float4*>(taps + (c0 + 3) * kConv);
        const float4 dt = a.full ? *reinterpret_cast<const float4*>(y + kOffTaps + w * kConv)
                                 : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 x0 = conv_in4(yall, (int) ld, ring, kKvHeads * kHeadDim, a.pos, r, 0, c0);
        const float4 x1 = conv_in4(yall, (int) ld, ring, kKvHeads * kHeadDim, a.pos, r, 1, c0);
        const float4 x2 = conv_in4(yall, (int) ld, ring, kKvHeads * kHeadDim, a.pos, r, 2, c0);
        const float4 x3 = conv_in4(yall, (int) ld, ring, kKvHeads * kHeadDim, a.pos, r, 3, c0);
        auto eval = [&](const float4& tp, float a0, float a1, float a2, float a3) {
            float acc = 0.f;
            acc = fmaf(a.full ? tp.w + dt.x : tp.w, a0, acc);
            acc = fmaf(a.full ? tp.z + dt.y : tp.z, a1, acc);
            acc = fmaf(a.full ? tp.y + dt.z : tp.y, a2, acc);
            acc = fmaf(a.full ? tp.x + dt.w : tp.x, a3, acc);
            return (acc + a0) * inv_k;
        };
        const float val0 = eval(tp0, x0.x, x1.x, x2.x, x3.x);
        const float val1 = eval(tp1, x0.y, x1.y, x2.y, x3.y);
        const float val2 = eval(tp2, x0.z, x1.z, x2.z, x3.z);
        const float val3 = eval(tp3, x0.w, x1.w, x2.w, x3.w);
        float ss = fmaf(val0, val0, 0.f);
        ss = fmaf(val1, val1, ss);
        ss = fmaf(val2, val2, ss);
        ss = fmaf(val3, val3, ss);
        ss = warp_sum(ss);
        const float f = which == 0 ? fminf(a.qk_clip / (sqrtf(ss) + 1e-6f), 1.f) : rsqrtf(ss / (float) kHeadDim + a.eps);
        float scale[2] = {};
        const int64_t cell = p % a.cap;
        const size_t row_bytes = (size_t) kv_cache_row_bytes(a.fp8, a.int8, a.nvfp4);
        void* cache = which ? a.v_cache : a.k_cache;
        if (a.nvfp4) {
            float val[4] = {val0, val1, val2, val3};
            void* row = static_cast<uint8_t*>(cache) + ((size_t) cell * kKvHeads + w) * row_bytes;
            prep::store_kv_nvfp4(row, val, f, which == 0, lane);
        } else if (a.int8) {
            float val[4] = {val0, val1, val2, val3};
            int8_scales(val, f, lane, scale);
            void* row = static_cast<uint8_t*>(cache) + ((size_t) cell * kKvHeads + w) * row_bytes;
#pragma unroll
            for (int u = 0; u < 4; ++u) store_kv(row, false, true, lane * 4 + u, val[u] * f, scale, lane);
        } else {
            store_kv4(cache, a.fp8, ((size_t) cell * kKvHeads + w) * kHeadDim + lane * 4,
                      val0 * f, val1 * f, val2 * f, val3 * f);
        }
    }
    // queries: warp w takes heads 3w .. 3w + 2
    for (int h = w * 3; h < w * 3 + 3; ++h) {
        const int i = lane * 4;
        const float4 yv = *reinterpret_cast<const float4*>(yq + kOffQ + h * kHeadDim + i);
        const float4 sv = *reinterpret_cast<const float4*>(a.q_scale + h * kHeadDim + i);
        const float q0 = yv.x * sv.x, q1 = yv.y * sv.y, q2 = yv.z * sv.z, q3 = yv.w * sv.w;
        float ss = fmaf(q0, q0, 0.f);
        ss = fmaf(q1, q1, ss);
        ss = fmaf(q2, q2, ss);
        ss = fmaf(q3, q3, ss);
        ss = warp_sum(ss);
        const float f = fminf(a.qk_clip / (sqrtf(ss) + 1e-6f), 1.f) * tau;
        float qf[4] = {__fmul_rn(q0, f), __fmul_rn(q1, f), __fmul_rn(q2, f), __fmul_rn(q3, f)};
        if (a.nvfp4) prep::hadamard128_warp(qf, lane);
        *reinterpret_cast<float4*>(a.q + ((size_t) r * kHeads + h) * kHeadDim + i) =
            make_float4(qf[0], qf[1], qf[2], qf[3]);
        // the relative state: 16 values, lanes 0..15
        const float rv = lane < kRel ? yq[kOffR + h * kRel + lane] * a.r_scale[h * kRel + lane] : 0.f;
        const float rs = warp_sum(rv * rv);
        const float fr = fminf(a.rel_clip / (sqrtf(rs) + 1e-6f), 1.f) * tau;
        if (lane < kRel) a.r[((size_t) r * kHeads + h) * kRel + lane] = rv * fr;
        if (lane == 0) a.sink[(size_t) r * kHeads + h] = yq[kOffSink + h];
    }
}

// The rings take the inputs of the window's last positions (after every row read the positions before the window).
__global__ void ring_store_kernel(const float* __restrict__ x, int ld, int off, int width, const int32_t* __restrict__ pos,
                                  int rows, float* __restrict__ ring) {
    const int first = rows > kConvRing ? rows - kConvRing : 0;
    const int r = first + blockIdx.y;
    if (r >= rows) return;
    float* dst = ring + (size_t) (pos[r] % kConvRing) * width;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < width; c += gridDim.x * blockDim.x)
        dst[c] = x[(size_t) r * ld + off + c];
}

void ring_store(const float* x, int ld, int off, int width, const int32_t* pos, int rows, float* ring, cudaStream_t s) {
    const int n = rows < kConvRing ? rows : kConvRing;
    ring_store_kernel<<<dim3((unsigned) ((width + 255) / 256), (unsigned) n), 256, 0, s>>>(x, ld, off, width, pos, rows, ring);
}

__global__ void attn_gate_kernel(const float* __restrict__ attn, const float* __restrict__ yq, int64_t yq_ld, int n4,
                                 float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    constexpr int kOut4 = (kHeads * kHeadDim) / 4;
    const int r = i / kOut4, c4 = i - r * kOut4;
    const float4 a = reinterpret_cast<const float4*>(attn)[i];
    const float4 g = *reinterpret_cast<const float4*>(yq + (size_t) r * yq_ld + kOffGate + c4 * 4);
    reinterpret_cast<float4*>(out)[i] =
        make_float4(a.x * sigmoidf_(g.x), a.y * sigmoidf_(g.y), a.z * sigmoidf_(g.z), a.w * sigmoidf_(g.w));
}

constexpr int kPostConvThreads = 192;
constexpr int kPostConvTile = 32;
static_assert(kWidth % (4 * kPostConvThreads) == 0, "kWidth splits into float4 blocks for post_conv");

__global__ void __launch_bounds__(kPostConvThreads)
    post_conv_kernel(const float* __restrict__ x, const int32_t* __restrict__ pos, const float* __restrict__ taps,
                     const float* __restrict__ ring, const float* __restrict__ add, int rows, float* __restrict__ out) {
    const int c = (blockIdx.x * kPostConvThreads + threadIdx.x) * 4;
    const int r0 = blockIdx.y * kPostConvTile;
    const int r1 = min(r0 + kPostConvTile, rows);
    const float inv = rsqrtf((float) kConv + 1.f);
    const float4 tp0 = *reinterpret_cast<const float4*>(taps + (c + 0) * kConv);
    const float4 tp1 = *reinterpret_cast<const float4*>(taps + (c + 1) * kConv);
    const float4 tp2 = *reinterpret_cast<const float4*>(taps + (c + 2) * kConv);
    const float4 tp3 = *reinterpret_cast<const float4*>(taps + (c + 3) * kConv);

    auto emit = [&](int r, const float4& v0, const float4& v1, const float4& v2, const float4& v3) {
        auto one = [&](const float4& tp, float a0, float a1, float a2, float a3) {
            float acc = 0.f;
            acc = fmaf(tp.w, a0, acc);
            acc = fmaf(tp.z, a1, acc);
            acc = fmaf(tp.y, a2, acc);
            acc = fmaf(tp.x, a3, acc);
            return __fmul_rn(acc + a0, inv);
        };
        float4 res = make_float4(one(tp0, v0.x, v1.x, v2.x, v3.x), one(tp1, v0.y, v1.y, v2.y, v3.y),
                                 one(tp2, v0.z, v1.z, v2.z, v3.z), one(tp3, v0.w, v1.w, v2.w, v3.w));
        const size_t off = (size_t) r * kWidth + c;
        if (add) {
            const float4 ad = *reinterpret_cast<const float4*>(add + off);
            res.x += ad.x;
            res.y += ad.y;
            res.z += ad.z;
            res.w += ad.w;
        }
        *reinterpret_cast<float4*>(out + off) = res;
    };

    int r = r0;
    for (; r < min(r1, kConv - 1); ++r) {
        const float4 v0 = conv_in4(x, kWidth, ring, kWidth, pos, r, 0, c);
        const float4 v1 = conv_in4(x, kWidth, ring, kWidth, pos, r, 1, c);
        const float4 v2 = conv_in4(x, kWidth, ring, kWidth, pos, r, 2, c);
        const float4 v3 = conv_in4(x, kWidth, ring, kWidth, pos, r, 3, c);
        emit(r, v0, v1, v2, v3);
    }
    if (r >= r1) return;
    float4 v1 = *reinterpret_cast<const float4*>(x + (size_t) (r - 1) * kWidth + c);
    float4 v2 = *reinterpret_cast<const float4*>(x + (size_t) (r - 2) * kWidth + c);
    float4 v3 = *reinterpret_cast<const float4*>(x + (size_t) (r - 3) * kWidth + c);
    for (; r < r1; ++r) {
        const float4 v0 = *reinterpret_cast<const float4*>(x + (size_t) r * kWidth + c);
        emit(r, v0, v1, v2, v3);
        v3 = v2;
        v2 = v1;
        v1 = v0;
    }
}

// ---- experts -----------------------------------------------------------------------------------------------------------

// One block classifies rows before touching the sequence or mapped memory. A RAM visit reserves a ticket even if
// aborted, so its merge cannot match an earlier visit's completion.
constexpr int kRingThreads = 256;
constexpr int kRingWords = (kBatchRows + 63) / 64;
static_assert(kRingWords <= 32, "a visit's rows' mask words fit a warp");
__global__ void __launch_bounds__(kRingThreads) moe_cpu_ring_kernel(const int32_t* __restrict__ ids, int rows, int k,
                                                                    const unsigned long long* __restrict__ blobs, int layer,
                                                                    int32_t* ids_m, CpuBell* bell, uint32_t* seq) {
    __shared__ unsigned long long ram_rows[kRingWords];
    __shared__ uint32_t stopped;
    const int n = rows * k;
    if (threadIdx.x < kRingWords) ram_rows[threadIdx.x] = 0ull;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kRingThreads) {
        if (!blobs[ids[i]]) {
            const int r = i / k;
            atomicOr(&ram_rows[r >> 6], 1ull << (r & 63));
        }
    }
    __syncthreads();
    unsigned long long any = 0ull;
#pragma unroll
    for (int j = 0; j < kRingWords; ++j) any |= ram_rows[j];
    if (!any) return;
    uint32_t ticket = 0;
    if (threadIdx.x == 0) {
        ticket = *seq + 1;
        if (!ticket) ticket = 1;
        *seq = ticket;
        stopped = bk::doorbell_load_acquire(&bell->abort);
    }
    __syncthreads();
    if (stopped) return;
    for (int i = threadIdx.x; i < n; i += kRingThreads) ids_m[i] = ids[i];
    if (threadIdx.x == 0) {
        bk::doorbell_store_relaxed(&bell->ticket, ticket);
        bk::doorbell_store_relaxed(&bell->ring_rows, seq[1]);
    }
    __threadfence_system();   // every writer's payload before the barrier, so the release below covers it
    __syncthreads();
    if (threadIdx.x == 0) bk::doorbell_store_release(&bell->ring, 1u | (uint32_t) layer << 8 | (uint32_t) rows << 16);
}

// The rows go to the host beside the router, so its quantization is done when the choices come. The buffer is the host's
// until it acknowledges the publication before, so a visit the host has not finished reading is never overwritten.
__global__ void __launch_bounds__(kRingThreads) moe_cpu_rows_kernel(const float* __restrict__ x, int rows, int layer, float* x_m,
                                                                    CpuBell* bell, uint32_t* seq) {
    // The host's last read of the buffer happens before its release of rows_ack, which happens before the acquire of it
    // here (or the spin's acquire fence), which the barriers order before this block's writes to the buffer.
    __shared__ uint32_t pub, stopped, acked, prev;
    if (threadIdx.x == 0) stopped = bk::doorbell_load_acquire(&bell->abort);   // three warps, in parallel
    if (threadIdx.x == 32) acked = bk::doorbell_load_acquire(&bell->rows_ack);
    if (threadIdx.x == 64) {
        prev = seq[1];
        seq[1] = prev + 1 ? prev + 1 : 1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        bool go = !stopped;
        if (go && prev && acked != prev) go = bk::doorbell_spin(&bell->rows_ack, prev, &bell->abort, 8);
        pub = go ? (prev + 1 ? prev + 1 : 1) : 0;
        if (go) bk::doorbell_store_relaxed(&bell->rows_shape, 1u | (uint32_t) layer << 8 | (uint32_t) rows << 16);
    }
    __syncthreads();
    if (!pub) return;
    constexpr int kVecs = kWidth / 4;
    for (int i = threadIdx.x; i < rows * kVecs; i += kRingThreads)
        reinterpret_cast<float4*>(x_m)[i] = reinterpret_cast<const float4*>(x)[i];
    __threadfence_system();   // every writer's rows and the shape before the barrier, so the release below covers them
    __syncthreads();
    if (threadIdx.x == 0) bk::doorbell_store_release(&bell->rows, pub);
}

constexpr int kMergeThreads = 256;
__global__ void __launch_bounds__(kMergeThreads) moe_cpu_merge_kernel(const int32_t* __restrict__ ids,
                                                                      const unsigned long long* __restrict__ blobs,
                                                                      const float* cpu, float* __restrict__ output,
                                                                      uint32_t* __restrict__ tally, CpuBell* bell,
                                                                      const uint32_t* seq) {
    const int p = blockIdx.x, e = ids[p];
    if (blobs[e]) return;
    if (bell) {   // the pool's rows land in mapped memory while this waits
        __shared__ uint32_t taken;
        if (threadIdx.x == 0) {
            const uint32_t ticket = *seq;
            taken = bk::doorbell_spin(&bell->done, ticket, &bell->abort, 8);
        }
        __syncthreads();
        if (!taken) return;
    }
    for (int c = threadIdx.x; c < kWidth; c += kMergeThreads) output[(size_t) p * kWidth + c] = __ldcv(cpu + (size_t) p * kWidth + c);
    if (threadIdx.x == 0 && tally) atomicAdd(tally + e, 1u);
}

constexpr int kAheadBlocks = 32;
constexpr uint64_t kAheadStep = 128 << 10;
// Block b requests steps b, b + blocks, ... of the blobs' first `bytes` laid end to end, 32 KiB at a time, then reads the
// step's last 16 bytes, so each block keeps one step in flight.
__global__ void __launch_bounds__(32) expert_read_ahead_kernel(const unsigned long long* __restrict__ blobs, const int32_t* __restrict__ n,
                                                               uint64_t bytes) {
    if (threadIdx.x != 0) return;
    const uint64_t total = (uint64_t) *n * bytes;
    uint32_t acc = 0;
    for (uint64_t o0 = (uint64_t) blockIdx.x * kAheadStep; o0 < total; o0 += (uint64_t) gridDim.x * kAheadStep) {
        const uint64_t o1 = min(o0 + kAheadStep, total);
        const char* last = nullptr;
        for (uint64_t o = o0; o < o1;) {
            const uint64_t i = o / bytes, ro = o - i * bytes;
            const uint64_t take = min(min(o1 - o, bytes - ro), (uint64_t) 32768);
            const char* src = (const char*) blobs[i] + ro;
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"((unsigned) take) : "memory");
            last = src + take - 16;
            o += take;
        }
        const uint4 w = __ldcg((const uint4*) last);
        acc ^= w.x ^ w.y ^ w.z ^ w.w;
    }
    if (acc == 0x9e3779b9u && total == 1) asm volatile("" ::"r"(acc));   // keeps the reads
}

// Every block loads its share of the experts' first `bytes`, 16 bytes a thread at a time, four loads in flight.
constexpr int kPrefetchBlocks = 170, kPrefetchThreads = 256, kPrefetchMax = 16;
__global__ void __launch_bounds__(kPrefetchThreads) expert_prefetch_kernel(const int32_t* __restrict__ ids, int n,
                                                                            const unsigned long long* __restrict__ blobs, uint64_t bytes,
                                                                            uint32_t* __restrict__ sink) {
    __shared__ unsigned long long addr[kPrefetchMax];
    __shared__ int nu;
    if (threadIdx.x == 0) {   // the distinct experts
        int m = 0;
        for (int i = 0; i < n; ++i) {
            bool seen = false;
            for (int j = 0; j < i; ++j) seen |= ids[j] == ids[i];
            if (!seen && blobs[ids[i]]) addr[m++] = blobs[ids[i]];   // 0: in RAM, the CPU's
        }
        nu = m;
    }
    __syncthreads();
    const uint64_t n16 = bytes / 16, total = (uint64_t) nu * n16, T = (uint64_t) gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (uint64_t c = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; c < total; c += 4 * T) {
        uint4 v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint64_t i = c + u * T;
            v[u] = i < total ? __ldcg(reinterpret_cast<const uint4*>((const char*) addr[i / n16] + (i % n16) * 16)) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    if (acc == 0x9e3779b9u) *sink = acc;   // so the loads are not dropped as unused
}

__global__ void moe_combine_kernel(const float* __restrict__ out, const float* __restrict__ w, int k, float* __restrict__ y,
                                   const int32_t* __restrict__ ids) {
    const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kWidth) return;
    float acc = 0.f;
    for (int s = 0; s < k; ++s)
        if (!ids || ids[r * k + s] >= 0) acc = fmaf(w[r * k + s], out[((size_t) r * k + s) * kWidth + c], acc);
    y[(size_t) r * kWidth + c] = acc;
}

__global__ void softcap_kernel(float* __restrict__ x, int n, int64_t ld, float cap) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.y;
    const float inv = 1.f / cap;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float& v = x[(size_t) r * ld + i];
        v = cap * tanhf(v * inv);
    }
}

// ---- LoopCD ----------------------------------------------------------------------------------------------------------

__global__ void loopcd_hidden_kernel(const float* __restrict__ weak, float* __restrict__ strong, int n, float omega) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        strong[i] = fmaf(omega, strong[i] - weak[i], strong[i]);
}

__global__ void loopcd_cache_copy_kernel(LoopcdCache c, const int32_t* __restrict__ pos, void* __restrict__ scratch,
                                         bool save, int rows) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int p = pos[r];
    const int cell = c.ring ? (int) ((int64_t) p % c.cap) : p;
    const int rb = c.row_bytes;
    const int kv_floats = kKvHeads * kHeadDim;
    const size_t cell_bytes = (size_t) kKvHeads * rb;
    char* s = (char*) scratch + (size_t) r * (2 * cell_bytes + 2 * (kv_floats + kWidth) * sizeof(float));
    char* sk = s;
    char* sv = sk + cell_bytes;
    float* srk = (float*) (sv + cell_bytes);
    float* srv = srk + kv_floats;
    float* sra = srv + kv_floats;
    float* srm = sra + kWidth;
    uint8_t* ck = c.k + (size_t) cell * cell_bytes;
    uint8_t* cv = c.v + (size_t) cell * cell_bytes;
    const int slot = p % kConvRing;
    float* kr = c.k_ring + (size_t) slot * kv_floats;
    float* vr = c.v_ring + (size_t) slot * kv_floats;
    float* ar = c.a_ring + (size_t) slot * kWidth;
    float* mr = c.m_ring + (size_t) slot * kWidth;
    for (size_t i = threadIdx.x; i < cell_bytes / 16; i += blockDim.x) {
        const size_t off = i * 16;
        uint4 v;
        if (save) {
            v = *reinterpret_cast<const uint4*>(ck + off);
            *reinterpret_cast<uint4*>(sk + off) = v;
            v = *reinterpret_cast<const uint4*>(cv + off);
            *reinterpret_cast<uint4*>(sv + off) = v;
        } else {
            v = *reinterpret_cast<const uint4*>(sk + off);
            *reinterpret_cast<uint4*>(ck + off) = v;
            v = *reinterpret_cast<const uint4*>(sv + off);
            *reinterpret_cast<uint4*>(cv + off) = v;
        }
    }
    // A visit without a ring leaves its scratch words untouched.
    if (kr && vr)
        for (int i = threadIdx.x; i < kv_floats; i += blockDim.x) {
            if (save) {
                srk[i] = kr[i];
                srv[i] = vr[i];
            } else {
                kr[i] = srk[i];
                vr[i] = srv[i];
            }
        }
    if (ar && mr)
        for (int i = threadIdx.x; i < kWidth; i += blockDim.x) {
            if (save) {
                sra[i] = ar[i];
                srm[i] = mr[i];
            } else {
                ar[i] = sra[i];
                mr[i] = srm[i];
            }
        }
}

struct Top2 {
    float v1, v2;
    int i1, i2;
};
struct Best {
    float v;
    int i;
};

__device__ __forceinline__ Top2 top2_merge(const Top2& a, const Top2& b) {
    Top2 o = {-INFINITY, -INFINITY, -1, -1};
    const float v[4] = {a.v1, a.v2, b.v1, b.v2};
    const int ix[4] = {a.i1, a.i2, b.i1, b.i2};
    for (int k = 0; k < 4; ++k) {
        if (v[k] > o.v1) { o.v2 = o.v1; o.i2 = o.i1; o.v1 = v[k]; o.i1 = ix[k]; }
        else if (v[k] > o.v2 && ix[k] != o.i1) { o.v2 = v[k]; o.i2 = ix[k]; }
    }
    return o;
}

__device__ __forceinline__ Best best_merge(const Best& a, const Best& b) { return a.v >= b.v ? a : b; }

__global__ void loopcd_combine_kernel(LoopcdCombine c) {
    const int r = blockIdx.x;
    if (r >= c.rows) return;
    const float* z = c.strong + (size_t) r * c.n;
    const float* zb = c.weak + (size_t) r * c.n;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, warps = blockDim.x >> 5;
    __shared__ Top2 sh_t[8];
    __shared__ Best sh_b[8], sh_wb[8];
    __shared__ float sh_stat[8][3];
    Top2 t = {-INFINITY, -INFINITY, -1, -1};
    Best b = {-INFINITY, -1}, wb = {-INFINITY, -1};
    float dot = 0.f, nz = 0.f, nw = 0.f;
    for (int i = threadIdx.x; i < c.n; i += blockDim.x) {
        const float x = z[i], y = zb[i];
        if (x > t.v1) { t.v2 = t.v1; t.i2 = t.i1; t.v1 = x; t.i1 = i; }
        else if (x > t.v2) { t.v2 = x; t.i2 = i; }
        b = best_merge(b, Best{x, i});
        wb = best_merge(wb, Best{y, i});
        if (c.debug) { dot = fmaf(x, y, dot); nz = fmaf(x, x, nz); }
        nw = fmaf(y, y, nw);
    }
    for (int m = 16; m; m >>= 1) {
        Top2 o = {__shfl_xor_sync(0xffffffffu, t.v1, m), __shfl_xor_sync(0xffffffffu, t.v2, m),
                      __shfl_xor_sync(0xffffffffu, t.i1, m), __shfl_xor_sync(0xffffffffu, t.i2, m)};
            t = top2_merge(t, o);
            b = best_merge(b, Best{__shfl_xor_sync(0xffffffffu, b.v, m), __shfl_xor_sync(0xffffffffu, b.i, m)});
            wb = best_merge(wb, Best{__shfl_xor_sync(0xffffffffu, wb.v, m), __shfl_xor_sync(0xffffffffu, wb.i, m)});
            if (c.debug) {
                dot += __shfl_xor_sync(0xffffffffu, dot, m);
                nz += __shfl_xor_sync(0xffffffffu, nz, m);
            }
            nw += __shfl_xor_sync(0xffffffffu, nw, m);
        }
        if (lane == 0) { sh_t[wid] = t; sh_b[wid] = b; sh_wb[wid] = wb; sh_stat[wid][0] = dot; sh_stat[wid][1] = nz; sh_stat[wid][2] = nw; }
        __syncthreads();
        if (wid == 0) {
            Top2 tt = lane < warps ? sh_t[lane] : Top2{-INFINITY, -INFINITY, -1, -1};
            Best bb = lane < warps ? sh_b[lane] : Best{-INFINITY, -1};
            Best ww = lane < warps ? sh_wb[lane] : Best{-INFINITY, -1};
            float d = lane < warps ? sh_stat[lane][0] : 0.f;
            float a = lane < warps ? sh_stat[lane][1] : 0.f;
            float e = lane < warps ? sh_stat[lane][2] : 0.f;
            for (int m = 16; m; m >>= 1) {
                Top2 o = {__shfl_xor_sync(0xffffffffu, tt.v1, m), __shfl_xor_sync(0xffffffffu, tt.v2, m),
                          __shfl_xor_sync(0xffffffffu, tt.i1, m), __shfl_xor_sync(0xffffffffu, tt.i2, m)};
                tt = top2_merge(tt, o);
                bb = best_merge(bb, Best{__shfl_xor_sync(0xffffffffu, bb.v, m), __shfl_xor_sync(0xffffffffu, bb.i, m)});
                ww = best_merge(ww, Best{__shfl_xor_sync(0xffffffffu, ww.v, m), __shfl_xor_sync(0xffffffffu, ww.i, m)});
                d += __shfl_xor_sync(0xffffffffu, d, m);
                a += __shfl_xor_sync(0xffffffffu, a, m);
                e += __shfl_xor_sync(0xffffffffu, e, m);
            }
            if (lane == 0) {
                sh_t[0] = tt; sh_b[0] = bb; sh_wb[0] = ww;
                sh_stat[0][0] = d; sh_stat[0][1] = a; sh_stat[0][2] = e;
            }
        }
        __syncthreads();
    t = sh_t[0]; b = sh_b[0]; wb = sh_wb[0];
    dot = sh_stat[0][0]; nz = sh_stat[0][1]; nw = sh_stat[0][2];
    float omega = c.strength;
    if (c.adaptive) {
        float sum = 0.f;
        for (int i = threadIdx.x; i < c.n; i += blockDim.x) sum += __expf(z[i] - t.v1);
        sum = warp_sum(sum);
        if (lane == 0) sh_stat[wid][0] = sum;
        __syncthreads();
        if (wid == 0) {
            sum = lane < warps ? sh_stat[lane][0] : 0.f;
            for (int m = 16; m; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
            if (lane == 0) sh_stat[0][0] = sum;
        }
        __syncthreads();
        const float div = fmaxf(sh_stat[0][0], 1.f);
        const float p1 = 1.f / div, p2 = __expf(t.v2 - t.v1) / div;
        omega = c.strength * fminf(1.f, fmaxf(0.f, 1.f - (p1 - p2)));
    }
    if (!c.valid || !(nw > 0.f)) omega = 0.f;   // an absent reference leaves the strong logits alone
    float* out = c.strong + (size_t) r * c.n;
    for (int i = threadIdx.x; i < c.n; i += blockDim.x) out[i] = fmaf(omega, z[i] - zb[i], z[i]);
    if (c.debug && c.stats && r < 4) {   // a few rows are enough for the per-request line
        const float den = sqrtf(fmaxf(nz * nw, 1e-20f));
        float* s = c.stats + (size_t) r * 3;
        s[0] = fminf(1.f, fmaxf(-1.f, dot / den));
        s[1] = b.i == wb.i ? 0.f : 1.f;
        s[2] = omega;
    }
}

}  // namespace

void attnres_mix(const MixStates& st, const float* queries, int n_q, int rows, float eps, float* out, int64_t out_stride,
                 void* stream) {
    if (rows <= 0) return;
    if (st.n < 1 || st.n > kMaxMix) throw std::runtime_error("inkling2 attnres_mix: state count");
    cudaStream_t s = (cudaStream_t) stream;
    switch (n_q) {
        case 1: attnres_mix_kernel<1><<<rows, kMixThreads, 0, s>>>(st, queries, eps, out, out_stride); break;
        case 3: attnres_mix_kernel<3><<<rows, kMixThreads, 0, s>>>(st, queries, eps, out, out_stride); break;
        case 4: attnres_mix_kernel<4><<<rows, kMixThreads, 0, s>>>(st, queries, eps, out, out_stride); break;
        default: throw std::runtime_error("inkling2 attnres_mix: query count");
    }
    check("attnres_mix");
}

void ctrl_pair_norm(const float* dest, const float* msg, int rows, float* pair, void* stream) {
    if (rows <= 0) return;
    ctrl_pair_norm_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(dest, msg, pair);
    check("ctrl_pair_norm");
}

void ctrl_blend(const float* dest, const float* msg, const float* gf, int rows, float* out, void* stream) {
    const int n = rows * kWidth;
    if (n <= 0) return;
    ctrl_blend_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(dest, msg, gf, n, out);
    check("ctrl_blend");
}

void attn_prepare(const AttnPrep& a, int rows, void* stream) {
    if (rows <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    attn_prepare_kernel<<<rows, kThreads, 0, s>>>(a);
    check("attn_prepare");
    ring_store(a.yk, (int) a.ldk, 0, kKvHeads * kHeadDim, a.pos, rows, a.k_ring, s);
    ring_store(a.yv, (int) a.ldv, 0, kKvHeads * kHeadDim, a.pos, rows, a.v_ring, s);
    check("attn_prepare/rings");
}

void attn_gate(const float* attn, const float* yq, int rows, float* out, void* stream, int64_t yq_ld) {
    const int n4 = rows * (kHeads * kHeadDim / 4);
    if (n4 <= 0) return;
    attn_gate_kernel<<<(n4 + 255) / 256, 256, 0, (cudaStream_t) stream>>>(attn, yq, yq_ld, n4, out);
    check("attn_gate");
}

void post_conv(const float* x, const int32_t* pos, const float* taps, float* ring, const float* add, int rows, float* out,
               void* stream) {
    if (rows <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    post_conv_kernel<<<dim3(kWidth / (4 * kPostConvThreads), (unsigned) ((rows + kPostConvTile - 1) / kPostConvTile)),
                       kPostConvThreads, 0, s>>>(x, pos, taps, ring, add, rows, out);
    check("post_conv");
    ring_store(x, kWidth, 0, kWidth, pos, rows, ring, s);
    check("post_conv/ring");
}

__global__ void heat_fold_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ layer, int row_stride, int rows,
                                 int k, int n_expert, uint32_t* __restrict__ tally) {
    const int v = blockIdx.x;
    const int32_t* vid = ids + (size_t) v * row_stride * k;
    uint32_t* t = tally + (size_t) layer[v] * n_expert;
    for (int i = threadIdx.x; i < rows * k; i += blockDim.x) atomicAdd(t + vid[i], 1u);
}

void heat_fold(const int32_t* ids, const int32_t* layer, int visits, int row_stride, int rows, int k, int n_expert,
               uint32_t* tally, void* stream) {
    if (visits <= 0 || rows <= 0) return;
    heat_fold_kernel<<<visits, 64, 0, (cudaStream_t) stream>>>(ids, layer, row_stride, rows, k, n_expert, tally);
    check("heat_fold");
}

void moe_cpu_rows(const float* x, int rows, int layer, float* x_m, CpuBell* bell, uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows > kBatchRows || layer < 0 || layer > 0xff) throw std::runtime_error("inkling2 moe_cpu_rows: rows or layer");
    moe_cpu_rows_kernel<<<1, kRingThreads, 0, (cudaStream_t) stream>>>(x, rows, layer, x_m, bell, seq);
    check("moe_cpu_rows");
}

void moe_cpu_ring(const int32_t* ids, int rows, int k, const unsigned long long* blobs, int layer, int32_t* ids_m, CpuBell* bell,
                  uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows > kBatchRows || rows * k > kMaxPairs || layer < 0 || layer > 0xff)
        throw std::runtime_error("inkling2 moe_cpu_ring: rows, pairs or layer");
    moe_cpu_ring_kernel<<<1, kRingThreads, 0, (cudaStream_t) stream>>>(ids, rows, k, blobs, layer, ids_m, bell, seq);
    check("moe_cpu_ring");
}

void moe_cpu_merge(const int32_t* ids, int rows, int k, const unsigned long long* blobs, const float* cpu, float* output,
                   uint32_t* tally, void* stream, CpuBell* bell, const uint32_t* seq) {
    if (rows <= 0) return;
    moe_cpu_merge_kernel<<<rows * k, kMergeThreads, 0, (cudaStream_t) stream>>>(ids, blobs, cpu, output, tally, bell, seq);
    check("moe_cpu_merge");
}

// Every 16 bytes of [p, p + bytes) read once through L2 (not L1), so the range has passed through L2 when the kernel ends;
// later traffic can still evict it. The loads fold into one word per thread, stored (atomically, so any number of threads
// may) only when it equals a fixed constant, so they are kept.
__global__ void __launch_bounds__(256) l2_fill_kernel(const uint4* __restrict__ p, uint64_t n, uint32_t* __restrict__ sink) {
    uint32_t acc = 0;
    for (uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (uint64_t) gridDim.x * blockDim.x) {
        const uint4 w = __ldcg(p + i);
        acc ^= w.x ^ w.y ^ w.z ^ w.w;
    }
    if (acc == 0x9e3779b9u) atomicExch(sink, acc);
}

void l2_fill(const void* p, uint64_t bytes, int blocks, uint32_t* sink, void* stream) {
    if (bytes == 0 || bytes % 16 || blocks <= 0) throw std::runtime_error("inkling2 l2_fill: bytes or blocks");
    l2_fill_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((const uint4*) p, bytes / 16, sink);
    check("l2_fill");
}

void expert_read_ahead(const unsigned long long* blobs, const int32_t* n, uint64_t bytes, void* stream) {
    if (bytes == 0 || bytes % 16) throw std::runtime_error("inkling2 expert_read_ahead: bytes");
    expert_read_ahead_kernel<<<kAheadBlocks, 32, 0, (cudaStream_t) stream>>>(blobs, n, bytes);
    check("expert_read_ahead");
}

void expert_prefetch(const int32_t* ids, int n, const unsigned long long* blobs, uint64_t bytes, uint32_t* sink, void* stream) {
    if (n <= 0) return;
    if (n > kPrefetchMax || bytes == 0 || bytes % 16) throw std::runtime_error("inkling2 expert_prefetch: experts or bytes");
    expert_prefetch_kernel<<<kPrefetchBlocks, kPrefetchThreads, 0, (cudaStream_t) stream>>>(ids, n, blobs, bytes, sink);
    check("expert_prefetch");
}

// Fused sigmoid router_select + moe_plan for single-token decode (rows == 1, n_expert == 128) in one 128-thread block.
// Eliminates router_select launch, 128-way shared atomicAdd, count atomicAdd, and ids HBM round-trip (bitwise match).
__global__ void __launch_bounds__(128)
router_select_plan_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int k,
                          float weight_scale, int32_t* __restrict__ ids, float* __restrict__ weights,
                          const unsigned long long* __restrict__ blobs, unsigned long long* __restrict__ ptr,
                          int32_t* __restrict__ start, int32_t* __restrict__ n_groups, int32_t* __restrict__ dst,
                          int32_t* __restrict__ tok, uint32_t* __restrict__ tally,
                          unsigned long long* __restrict__ rec_blobs, int32_t* __restrict__ rec_n) {
    constexpr int NE = 128;
    __shared__ unsigned long long blob[NE];
    __shared__ unsigned long long gblob[NE];
    __shared__ float sb[NE];
    __shared__ float sel[16];
    __shared__ int32_t first[NE];
    __shared__ int32_t sid[16];
    __shared__ int wsum[4][2];
    __shared__ int groups;
    const int e = threadIdx.x, w = e >> 5, lane = e & 31;
    const unsigned long long my_blob = blobs[e];
    blob[e] = my_blob;
    const float my_bias = bias[e];
    bk::pdl_wait();
    bk::pdl_launch_dependents();

    const float sc_raw = 1.f / (1.f + expf(-logits[e]));
    const float sc = isnan(sc_raw) ? 0.f : sc_raw;
    const float b_raw = sc_raw + my_bias;
    const float b = isnan(b_raw) ? -INFINITY : b_raw;
    sb[e] = b;
    __syncthreads();

    int rank = 0;
#pragma unroll 8
    for (int j = 0; j < NE; ++j) {
        const float bj = sb[j];
        rank += (bj > b) | ((bj == b) & (j < e));
    }
    int c = 0;
    if (rank < k) {
        sel[rank] = sc;
        ids[rank] = e;
        sid[rank] = e;
        if (my_blob) c = 1;
    }
    __syncthreads();

    if (e == 0) {
        float sum = 0.f;
        for (int r = 0; r < k; ++r) sum += sel[r];
        const float denom = sum + 1e-20f;
        for (int r = 0; r < k; ++r) weights[r] = sel[r] / denom * weight_scale;
    }

    int sv = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int tv = __shfl_up_sync(0xffffffffu, sv, o);
        if (lane >= o) sv += tv;
    }
    if (lane == 31) wsum[w][0] = sv;
    __syncthreads();

    int at = 0;
    for (int j = 0; j < w; ++j) at += wsum[j][0];
    first[e] = at + sv - c;
    if (c > 0) {
        gblob[at + sv - 1] = my_blob;
        ptr[at + sv - 1] = my_blob;
        start[at + sv - 1] = at + sv - 1;
    }
    if (e == NE - 1) {
        start[at + sv] = at + sv;
        start[at + sv + 1] = at + sv;
        *n_groups = at + sv;
        groups = at + sv;
    }
    __syncthreads();

    if (rec_blobs && e < kAheadExperts) {
        const int ng = groups;
        rec_blobs[e] = e < ng ? gblob[e] : 0ull;
        if (e == 0) *rec_n = ng < kAheadExperts ? ng : kAheadExperts;
    }
    if (tally && c) atomicAdd(&tally[e], 1u);
    if (e < k) {
        const int x = sid[e];
        if (blob[x]) {
            const int pos = first[x];
            dst[pos] = e;
            tok[pos] = 0;
        }
    }
}

// Fused sigmoid router_select + moe_plan for multi-row windows (rows = 2..kBatchRows, n_expert == 128, k <= 16).
// Eight warps select Top-k per row in registers (zero per-row barriers), then build the exact moe_plan group tables.
__global__ void __launch_bounds__(256)
router_select_plan_multi_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int rows, int k,
                                float weight_scale, int32_t* __restrict__ ids, float* __restrict__ weights,
                                const unsigned long long* __restrict__ blobs, unsigned long long* __restrict__ ptr,
                                int32_t* __restrict__ start, int32_t* __restrict__ n_groups, int32_t* __restrict__ dst,
                                int32_t* __restrict__ tok, uint32_t* __restrict__ tally,
                                unsigned long long* __restrict__ rec_blobs, int32_t* __restrict__ rec_n) {
    constexpr int NE = 128;
    __shared__ unsigned long long blob[NE];
    __shared__ unsigned long long gblob[NE];
    __shared__ float sbias[NE];
    __shared__ int32_t count[NE];
    __shared__ int32_t first[NE];
    __shared__ int32_t sid[kMaxPairs];
    __shared__ int32_t wcnt[8 * NE];
    __shared__ int wsum[4][2];
    __shared__ int groups;

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid < NE) {
        blob[tid] = blobs[tid];
        sbias[tid] = bias[tid];
        count[tid] = 0;
    }
    for (int j = tid; j < 8 * NE; j += 256) wcnt[j] = 0;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __syncthreads();

    float bias_reg[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) bias_reg[j] = sbias[lane + 32 * j];

    for (int r = w; r < rows; r += 8) {
        const float* rl = logits + (size_t) r * NE;
        float sc[4], b[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float lg = rl[lane + 32 * j];
            const float sc_raw = 1.f / (1.f + expf(-lg));
            sc[j] = isnan(sc_raw) ? 0.f : sc_raw;
            const float bj = sc_raw + bias_reg[j];
            b[j] = isnan(bj) ? -INFINITY : bj;
        }
        int sel_id = 0;
        float sel_s = 0.f;
        unsigned taken = 0;
        for (int rank = 0; rank < k; ++rank) {
            float bv = -INFINITY, bs = 0.f;
            int bi = NE;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((taken >> j) & 1u) continue;
                const int idx = lane + 32 * j;
                if (b[j] > bv || (b[j] == bv && idx < bi)) {
                    bv = b[j];
                    bi = idx;
                    bs = sc[j];
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                const float os = __shfl_xor_sync(0xffffffffu, bs, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bs = os;
                }
            }
            if (lane == rank) {
                sel_id = bi;
                sel_s = bs;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (bi == lane + 32 * j) taken |= 1u << j;
        }
        float sum = 0.f;
        for (int rank = 0; rank < k; ++rank) sum += __shfl_sync(0xffffffffu, sel_s, rank);
        if (lane < k) {
            const int i = r * k + lane;
            ids[i] = sel_id;
            sid[i] = sel_id;
            weights[i] = sel_s / (sum + 1e-20f) * weight_scale;
            if (blob[sel_id]) atomicAdd(&count[sel_id], 1);
        }
    }
    __syncthreads();

    if (tid < NE) {
        const int c = count[tid];
        int s = c, used = c > 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up_sync(0xffffffffu, s, o), u = __shfl_up_sync(0xffffffffu, used, o);
            if (lane >= o) {
                s += t;
                used += u;
            }
        }
        if (lane == 31) {
            wsum[w][0] = s;
            wsum[w][1] = used;
        }
    }
    __syncthreads();

    if (tid < NE) {
        const int c = count[tid];
        int s = c, used = c > 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up_sync(0xffffffffu, s, o), u = __shfl_up_sync(0xffffffffu, used, o);
            if (lane >= o) {
                s += t;
                used += u;
            }
        }
        int at = 0, g = 0;
        for (int j = 0; j < w; ++j) {
            at += wsum[j][0];
            g += wsum[j][1];
        }
        first[tid] = at + s - c;
        if (c > 0) {
            gblob[g + used - 1] = blob[tid];
            ptr[g + used - 1] = blob[tid];
            start[g + used - 1] = at + s - c;
        }
        if (tid == NE - 1) {
            start[g + used] = at + s;
            start[g + used + 1] = at + s;
            *n_groups = g + used;
            groups = g + used;
        }
        if (tally && c) atomicAdd(&tally[tid], (uint32_t) c);
    }
    __syncthreads();

    if (rec_blobs && tid < kAheadExperts) {
        const int ng = groups;
        rec_blobs[tid] = tid < ng ? gblob[tid] : 0ull;
        if (tid == 0) *rec_n = ng < kAheadExperts ? ng : kAheadExperts;
    }
    bk::plan_entries<256>(sid, rows * k, k, NE, blob, first, wcnt, dst, tok);
}

void router_select_plan(const float* logits, const float* bias, int rows, int k, int n_expert, float weight_scale,
                        int32_t* ids, float* weights, const unsigned long long* blobs, unsigned long long* ptr,
                        int32_t* start, int32_t* n_groups, int32_t* dst, int32_t* tok, void* stream,
                        uint32_t* tally, unsigned long long* rec_blobs, int32_t* rec_n) {
    if (rows <= 0) return;
    if (n_expert != 128 || rows * k > kMaxPairs || k > 16)
        throw std::runtime_error("inkling2 router_select_plan: unsupported geometry");
    if (rows == 1) {
        bk::launch_pdl(router_select_plan_kernel, dim3(1), dim3(128), 0, (cudaStream_t) stream, logits, bias, k,
                       weight_scale, ids, weights, blobs, ptr, start, n_groups, dst, tok, tally, rec_blobs, rec_n);
    } else {
        bk::launch_pdl(router_select_plan_multi_kernel, dim3(1), dim3(256), 0, (cudaStream_t) stream, logits, bias, rows, k,
                       weight_scale, ids, weights, blobs, ptr, start, n_groups, dst, tok, tally, rec_blobs, rec_n);
    }
    check("router_select_plan");
}

void moe_combine(const float* out, const float* w, int rows, int k, float* y, void* stream, const int32_t* ids) {
    if (rows <= 0) return;
    moe_combine_kernel<<<dim3((kWidth + 255) / 256, (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(out, w, k, y, ids);
    check("moe_combine");
}

void softcap(float* x, int rows, int n, int64_t ld, float cap, void* stream) {
    if (rows <= 0 || n <= 0 || cap <= 0.f) return;
    bk::launch_pdl(softcap_kernel, dim3(256, (unsigned) rows), dim3(256), 0, (cudaStream_t) stream, x, n, ld, cap);
    check("softcap");
}

void loopcd_hidden(const float* weak, float* strong, int rows, int width, float omega, void* stream) {
    const int n = rows * width;
    if (n <= 0) return;
    loopcd_hidden_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(weak, strong, n, omega);
    check("loopcd_hidden");
}

size_t loopcd_cache_scratch_bytes(int rows, int row_bytes) {
    return (size_t) rows * (2 * (size_t) kKvHeads * row_bytes + 2 * (kKvHeads * kHeadDim + kWidth) * sizeof(float));
}

void loopcd_cache_copy(const LoopcdCache& c, const int32_t* pos, int rows, void* scratch, bool save, void* stream) {
    if (rows <= 0) return;
    loopcd_cache_copy_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(c, pos, scratch, save, rows);
    check("loopcd_cache_copy");
}

void loopcd_combine(const LoopcdCombine& c, void* stream) {
    if (c.rows <= 0 || c.n <= 0) return;
    loopcd_combine_kernel<<<c.rows, 256, 0, (cudaStream_t) stream>>>(c);
    check("loopcd_combine");
}

}  // namespace basalt::models::inkling2
