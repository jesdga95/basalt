// src/models/mistral5/kernels/streams.cu - the wide residual's step: a sublayer's write into the streams and the next
// reads through their norms, one launch; and the squared ReLU with its q8_1 codes
// (basalt/models/mistral5/kernels.hpp). A cluster of blocks per row, each a slice of it; a thread holds the same values of
// every stream, so the write and the reads need no other thread until the norms' sums, which add in a fixed order (the
// blocks' through each other's shared memory): a row's bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"
#include "basalt/throw.hpp"
#include "../../../kernels/cuda/sm_count_cache.hpp"
#include "q8_1_put.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;
namespace cg = cooperative_groups;

constexpr int kSplit = 8;      // blocks a row: a cluster, their norms' sums through each other's shared memory
constexpr int kThreads = 128;
constexpr int kStepRowsFrom = 256;   // rows from which stream_step runs a block a row
constexpr int kPer = 4;        // values a thread at most: rows of up to kSplit * kThreads * kPer = 4,096

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

struct StepArgs {
    float* streams;
    const float *update, *update2, *write, *retain;
    float max_forget, eps;
    int width, reads;
    StreamRead read[2];
};

// Row blockIdx.y, its slice blockIdx.x of width / kSplit values (thread t its values t + kThreads k).
template <int Width>
__device__ __forceinline__ void step(const StepArgs& a, int r, int slice) {
    // A full slice has the same number of values on every lane. Only a partial slice needs bounds tests.
    constexpr bool full = Width != 0;
    constexpr int per = full ? Width / (kSplit * kThreads) : kPer;
    static_assert(Width % (kSplit * kThreads) == 0);
    __shared__ float2 part[kThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    const int W = full ? Width : a.width, n = W / kSplit, base = slice * n;
    // the sublayers' gates and norms are weights: in registers before the wait, during the previous kernel's tail
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
    float f[2][kStreams], nrm[2][per];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
#pragma unroll
        for (int k = 0; k < per; ++k)
            nrm[j][k] = j < a.reads && (full || threadIdx.x + k * kThreads < n) ? a.read[j].norm[base + threadIdx.x + k * kThreads] : 0.f;
    }
    bk::pdl_wait();
    float* x = a.streams + (size_t) r * kStreams * W;
    float v[kStreams][per];
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const int i = base + threadIdx.x + k * kThreads;
        if (!full && threadIdx.x + k * kThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            u = a.update[(size_t) r * W + i];
            if (a.update2) u += a.update2[(size_t) r * W + i];
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = x[(size_t) s * W + i];
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                x[(size_t) s * W + i] = xs;
            }
            v[s][k] = xs;
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;   // every block of the cluster returns here: no cluster barrier below is waited for
    float o[2][per], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const bool in = (full || threadIdx.x + k * kThreads < n);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s) t += f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
    // the row's sums: each block's in warp order, then the cluster's in block order
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = make_float2(ss[0], ss[1]);
    cg::cluster_group cl = cg::this_cluster();
    // Every destination must have started before its first remote write. Send this
    // slice to each block once so all its warps can sum the slices locally.
    cl.sync();
    if (threadIdx.x < kSplit) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kThreads / 32; ++w) t.x += part[w].x, t.y += part[w].y;
        *cl.map_shared_rank(slice_sum + slice, threadIdx.x) = t;
    }
    cl.sync();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < per; ++k) {
            if (!full && threadIdx.x + k * kThreads >= n) break;
            const int i = base + threadIdx.x + k * kThreads;
            const float y = o[j][k] * inv[j] * nrm[j][k];
            rd.out[(size_t) r * W + i] = y;
            if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
        }
    }
}

template <int Width>
__global__ void __cluster_dims__(kSplit, 1, 1) __launch_bounds__(kThreads) step_kernel(const StepArgs a) {
    step<Width>(a, blockIdx.y, blockIdx.x);
}

// A short write with Q8_1 on the final read. Keep the slices and sum order of step<3072>,
// but evaluate the gates across lanes and overlap cluster arrival with the local work.
template <int Reads>
__device__ __forceinline__ void step_narrow(const StepArgs& a, int r, int sl) {
    static_assert(Reads == 1 || Reads == 2);
    static_assert(kStreams == 3 && kSplit == 8 && kThreads == 128);
    constexpr int W = 3072, per = W / (kSplit * kThreads);
    constexpr unsigned all = 0xffffffffu;
    const int lane = threadIdx.x & 31, tt = threadIdx.x;
    const int base = sl * (W / kSplit) + tt;
    __shared__ float2 part[kThreads / 32];
    __shared__ float2 slice_sum[kSplit];

    cg::cluster_group cl = cg::this_cluster();
    auto started = cl.barrier_arrive();
    // Lanes 0..3 write, 4..7 retain, 8..11 and 12..15 read. The fourth lane of each group
    // repeats a valid load. Only the first three feed the shuffles.
    const int kset = (lane >> 2) & 3, member = lane & 3;
    const float* source = kset < 2 ? (kset == 0 ? a.write : a.retain)
                                   : (kset == 2 ? a.read[0].logit : a.read[Reads - 1].logit);
    const float gate = source[member == 3 ? 0 : member];
    float norm[Reads][per], f[Reads][kStreams], wr[kStreams], ret[kStreams];
#pragma unroll
    for (int j = 0; j < Reads; ++j)
#pragma unroll
        for (int k = 0; k < per; ++k) norm[j][k] = a.read[j].norm[base + k * kThreads];
    const float sig = sigmoidf(kset == 1 ? -gate : gate);
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        wr[s] = 2.0f * __shfl_sync(all, sig, s);
        ret[s] = 1.0f - a.max_forget * __shfl_sync(all, sig, 4 + s);
#pragma unroll
        for (int j = 0; j < Reads; ++j) f[j][s] = __shfl_sync(all, sig, 8 + 4 * j + s);
    }
    bk::pdl_wait();
    const int row = r * W;
    float* stream = a.streams + row * kStreams;
    float values[kStreams][per];
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const int i = base + k * kThreads;
        float u = a.update[row + i];
        if (a.update2) u += a.update2[row + i];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float x = stream[s * W + i];
            x = x * ret[s] + u * wr[s];
            stream[s * W + i] = x;
            values[s][k] = x;
        }
    }
    bk::pdl_launch_dependents();
    float out[Reads][per], ss[2] = {};
#pragma unroll
    for (int k = 0; k < per; ++k)
#pragma unroll
        for (int j = 0; j < Reads; ++j) {
            float t = 0.f;
#pragma unroll
            for (int s = 0; s < kStreams; ++s) t += f[j][s] * values[s][k];
            out[j][k] = t;
            ss[j] += t * t;
        }
#pragma unroll
    for (int d = 16; d; d >>= 1)
#pragma unroll
        for (int j = 0; j < Reads; ++j) ss[j] += __shfl_xor_sync(all, ss[j], d);

    // The split barrier guarantees remote blocks exist. The local barrier
    // publishes all four warp sums before the send to each destination.
    cl.barrier_wait(static_cast<decltype(started)&&>(started));
    if (lane == 0) part[tt >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (tt < kSplit) {
        float2 t = make_float2(0.f, 0.f);
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) {
            t.x += part[w].x;
            if constexpr (Reads == 2) t.y += part[w].y;
        }
        *cl.map_shared_rank(slice_sum + sl, tt) = t;
    }
    cl.sync();
    float tot[Reads] = {};
#pragma unroll
    for (int b = 0; b < kSplit; ++b) {
        tot[0] += slice_sum[b].x;
        if constexpr (Reads == 2) tot[1] += slice_sum[b].y;
    }
#pragma unroll
    for (int j = 0; j < Reads; ++j) {
        const float inv = 1.f / sqrtf(tot[j] / (float) W + a.eps);
#pragma unroll
        for (int k = 0; k < per; ++k) {
            const int i = base + k * kThreads;
            const float y = out[j][k] * inv * norm[j][k];
            a.read[j].out[row + i] = y;
            if (j == Reads - 1) q8_1_put(y, static_cast<Q81*>(a.read[j].out_q) + r * (W / 32), i);
        }
    }
}

template <int Reads>
__global__ void __cluster_dims__(kSplit, 1, 1) __launch_bounds__(kThreads) step_narrow_kernel(const StepArgs a) {
    step_narrow<Reads>(a, blockIdx.y, blockIdx.x);
}

// step_kernel for many rows: a row a block of kSplit * kThreads threads (no cluster), slice b of it threads b * kThreads ..
// and the sums in the same order (a slice's warps in order, then the slices in order), so the same bits.
template <bool MX>
__global__ void __launch_bounds__(kSplit * kThreads) step_rows_kernel(const StepArgs a) {
    __shared__ float2 part[kSplit][kThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    bk::pdl_wait();
    const int r = blockIdx.x, W = a.width, n = W / kSplit, sl = threadIdx.x / kThreads, tt = threadIdx.x % kThreads;
    const int base = sl * n;
    float* x = a.streams + (size_t) r * kStreams * W;
    float v[kStreams][kPer];
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int i = base + tt + k * kThreads;
        if (tt + k * kThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            u = a.update[(size_t) r * W + i];
            if (a.update2) u += a.update2[(size_t) r * W + i];
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = x[(size_t) s * W + i];
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                x[(size_t) s * W + i] = xs;
            }
            v[s][k] = xs;
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;
    float f[2][kStreams];
#pragma unroll
    for (int j = 0; j < (MX ? 1 : 2); ++j)
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
    float o[2][kPer], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const bool in = tt + k * kThreads < n;
#pragma unroll
        for (int j = 0; j < (MX ? 1 : 2); ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s) t += f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((tt & 31) == 0) part[sl][tt >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (tt == 0) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kThreads / 32; ++w) t.x += part[sl][w].x, t.y += part[sl][w].y;
        slice_sum[sl] = t;
    }
    __syncthreads();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < (MX ? 1 : 2); ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            if (tt + k * kThreads >= n) break;
            const int i = base + tt + k * kThreads;
            const float y = o[j][k] * inv[j] * rd.norm[i];
            const size_t col = (size_t) r * W + i;
            if constexpr (MX) {
                prefill::mxfp8::put_block(y, rd.out_mx, col, gridDim.x, W);
            } else if (rd.out_bf16) {
                // Each projection rounds the normed value directly, before it leaves the register.
                const uint16_t hi = bk::bf16_from_f32(y);
                rd.out_bf16[col] = hi;
                if (rd.out_bf16_lo) {
                    const float hf = __uint_as_float((uint32_t) hi << 16);
                    rd.out_bf16_lo[col] = __bfloat16_as_ushort(__float2bfloat16_rn(__fsub_rn(y, hf)));
                }
                if (rd.out_mx) prefill::mxfp8::put_block(y, rd.out_mx, col, gridDim.x, W);
            } else if (rd.out_mx) {
                prefill::mxfp8::put_block(y, rd.out_mx, col, gridDim.x, W);
            } else if (rd.out) {
                rd.out[col] = y;
                if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
            }
        }
    }
}

__device__ __forceinline__ void put_block_v4(float4 y, void* planes, int r, int rows, int W, int iv, int lane) {
    float amax = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
#pragma unroll
    for (int d = 4; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    float sc;
    const uint8_t sb = prefill::mxfp8::block_scale(amax, sc);
    const uint16_t p0 =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(y.x * sc, y.y * sc), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p1 =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(y.z * sc, y.w * sc), __NV_SATFINITE, __NV_E4M3);
    auto* codes = static_cast<uint8_t*>(planes);
    *reinterpret_cast<uint32_t*>(codes + (size_t) r * W + (size_t) iv * 4) = (uint32_t) p0 | ((uint32_t) p1 << 16);
    const uint32_t s0 = __shfl_sync(0xffffffffu, (uint32_t) sb, 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, (uint32_t) sb, 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, (uint32_t) sb, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, (uint32_t) sb, 24);
    if (lane == 0) {
        auto* scales = codes + prefill::mxfp8::scale_off(rows, W);
        *reinterpret_cast<uint32_t*>(scales + (size_t) r * (W >> 5) + ((size_t) iv >> 3)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// Vectorized 4-wide block-per-row step (256 threads = 8 warps = 1 warp/slice) for W in {3072, 4096} without q8_1.
// Lane L owns 4 consecutive virtual threads (4*L + 0..3) of slice sl: accumulates 4 independent ss lanes in k order,
// mirrors original XOR 16,8,4 via XOR 4,2,1 and XOR 2,1 via (x+z)+(y+w), then sums lanes 0,8,16,24 in order.
// Bit-exact against step_kernel / step_rows_kernel while using float4/uint2/uint32_t coalesced memory ops, hoisted
// gate sigmoids, and a single CTA barrier for the norm reduction.
template <int Per, bool MX>
__global__ void __launch_bounds__(kSplit * 32) step_rows_v4_kernel(const StepArgs a) {
    constexpr int W = kSplit * 128 * Per;
    constexpr int kSliceVecs = 32 * Per;
    __shared__ float s_wr[kStreams];
    __shared__ float s_ret[kStreams];
    __shared__ float s_f[MX ? 1 : 2][kStreams];
    __shared__ float2 slice_sum[kSplit];
    const int tid = threadIdx.x;
    if (tid < kStreams) {
        if (a.write) {
            s_wr[tid] = 2.0f * sigmoidf(a.write[tid]);
            s_ret[tid] = 1.0f - a.max_forget * sigmoidf(-a.retain[tid]);
        }
        s_f[0][tid] = 0 < a.reads ? sigmoidf(a.read[0].logit[tid]) : 0.f;
        if constexpr (!MX) s_f[1][tid] = 1 < a.reads ? sigmoidf(a.read[1].logit[tid]) : 0.f;
    }
    __syncthreads();
    bk::pdl_wait();
    const int r = blockIdx.x, sl = tid >> 5, lane = tid & 31;
    const int base_v = sl * kSliceVecs;
    float* x = a.streams + (size_t) r * kStreams * W;
    float4 o[MX ? 1 : 2][Per];
    float4 ss = make_float4(0.f, 0.f, 0.f, 0.f);
    const bool has_w = a.write != nullptr;
    const bool has_u2 = has_w && a.update2 != nullptr;
    const bool r0_live = a.reads > 0;
    const bool r1_live = !MX && a.reads > 1;
#pragma unroll
    for (int k = 0; k < Per; ++k) {
        const int iv = base_v + k * 32 + lane;
        float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
        if (has_w) {
            u = reinterpret_cast<const float4*>(a.update + (size_t) r * W)[iv];
            if (has_u2) {
                const float4 u2 = reinterpret_cast<const float4*>(a.update2 + (size_t) r * W)[iv];
                u.x += u2.x;
                u.y += u2.y;
                u.z += u2.z;
                u.w += u2.w;
            }
        }
        float4 t0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 t1 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float4* xp = reinterpret_cast<float4*>(x + (size_t) s * W) + iv;
            float4 xs = *xp;
            if (has_w) {
                const float rs = s_ret[s], ws = s_wr[s];
                xs.x = xs.x * rs + u.x * ws;
                xs.y = xs.y * rs + u.y * ws;
                xs.z = xs.z * rs + u.z * ws;
                xs.w = xs.w * rs + u.w * ws;
                *xp = xs;
            }
            if (r0_live) {
                const float f0 = s_f[0][s];
                t0.x += f0 * xs.x;
                t0.y += f0 * xs.y;
                t0.z += f0 * xs.z;
                t0.w += f0 * xs.w;
            }
            if constexpr (!MX) {
                if (r1_live) {
                    const float f1 = s_f[1][s];
                    t1.x += f1 * xs.x;
                    t1.y += f1 * xs.y;
                    t1.z += f1 * xs.z;
                    t1.w += f1 * xs.w;
                }
            }
        }
        if (r0_live) {
            o[0][k] = t0;
            ss.x += t0.x * t0.x;
            ss.y += t0.y * t0.y;
            ss.z += t0.z * t0.z;
            ss.w += t0.w * t0.w;
        }
        if constexpr (!MX) {
            if (r1_live) o[1][k] = t1;
        }
    }
    bk::pdl_launch_dependents();
    if (!r0_live) return;
    auto reduce_slice = [](float4 s) -> float {
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            s.x += __shfl_xor_sync(0xffffffffu, s.x, off);
            s.y += __shfl_xor_sync(0xffffffffu, s.y, off);
            s.z += __shfl_xor_sync(0xffffffffu, s.z, off);
            s.w += __shfl_xor_sync(0xffffffffu, s.w, off);
        }
        const float wsum = (s.x + s.z) + (s.y + s.w);
        const float p0 = wsum;
        const float p1 = __shfl_sync(0xffffffffu, wsum, 8);
        const float p2 = __shfl_sync(0xffffffffu, wsum, 16);
        const float p3 = __shfl_sync(0xffffffffu, wsum, 24);
        float t = 0.f;
        t += p0;
        t += p1;
        t += p2;
        t += p3;
        return t;
    };
    const float st0 = reduce_slice(ss);
    float st1 = 0.f;
    if constexpr (!MX) {
        // Defer the second norm until the update temporaries are dead, keeping the same k order.
        if (r1_live) {
            float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int k = 0; k < Per; ++k) {
                const float4 t1 = o[1][k];
                s.x += t1.x * t1.x;
                s.y += t1.y * t1.y;
                s.z += t1.z * t1.z;
                s.w += t1.w * t1.w;
            }
            st1 = reduce_slice(s);
        }
    }
    if (lane == 0) slice_sum[sl] = make_float2(st0, st1);
    __syncthreads();
    float2 tot = make_float2(0.f, 0.f);
#pragma unroll
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
    auto emit_bf16_lo = [](float y, uint16_t hi) -> uint16_t {
        const float hf = __uint_as_float((uint32_t) hi << 16);
        return __bfloat16_as_ushort(__float2bfloat16_rn(__fsub_rn(y, hf)));
    };
#pragma unroll
    for (int j = 0; j < (MX ? 1 : 2); ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
        const float4* nrm4 = reinterpret_cast<const float4*>(rd.norm);
#pragma unroll
        for (int k = 0; k < Per; ++k) {
            const int iv = base_v + k * 32 + lane;
            const float4 nrm = nrm4[iv];
            const float4 y = make_float4(o[j][k].x * inv[j] * nrm.x, o[j][k].y * inv[j] * nrm.y,
                                         o[j][k].z * inv[j] * nrm.z, o[j][k].w * inv[j] * nrm.w);
            if constexpr (MX) {
                put_block_v4(y, rd.out_mx, r, (int) gridDim.x, W, iv, lane);
            } else if (rd.out_bf16) {
                const uint16_t h0 = bk::bf16_from_f32(y.x);
                const uint16_t h1 = bk::bf16_from_f32(y.y);
                const uint16_t h2 = bk::bf16_from_f32(y.z);
                const uint16_t h3 = bk::bf16_from_f32(y.w);
                *reinterpret_cast<uint2*>(rd.out_bf16 + (size_t) r * W + (size_t) iv * 4) =
                    make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
                if (rd.out_bf16_lo) {
                    const uint16_t l0 = emit_bf16_lo(y.x, h0);
                    const uint16_t l1 = emit_bf16_lo(y.y, h1);
                    const uint16_t l2 = emit_bf16_lo(y.z, h2);
                    const uint16_t l3 = emit_bf16_lo(y.w, h3);
                    *reinterpret_cast<uint2*>(rd.out_bf16_lo + (size_t) r * W + (size_t) iv * 4) =
                        make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16), (uint32_t) l2 | ((uint32_t) l3 << 16));
                }
                if (rd.out_mx) put_block_v4(y, rd.out_mx, r, (int) gridDim.x, W, iv, lane);
            } else if (rd.out_mx) {
                put_block_v4(y, rd.out_mx, r, (int) gridDim.x, W, iv, lane);
            } else if (rd.out) {
                reinterpret_cast<float4*>(rd.out + (size_t) r * W)[iv] = y;
            }
        }
    }
}

// y = relu(cap tanh(x / cap))^2 and its q8_1 codes: a warp a block of 32 values
__device__ __forceinline__ void pack_mx(float y, int index, uint8_t* dst, uint8_t* scales) {
    // The unsigned bit order is monotonic on nonnegative magnitudes.
    const unsigned mag = __float_as_uint(fmaxf(0.f, fabsf(y)));
    const float amax = __uint_as_float(__reduce_max_sync(0xffffffffu, mag));
    uint8_t sb = 0;
    float mul = 0.f;
    if (amax > 0.f) {
        const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
        const int e = (int) ((bits >> 23) & 255u) - 127 + ((bits & 0x7fffffu) != 0u);
        sb = (uint8_t) (min(127, max(-127, e)) + 127);
        mul = sb == 0 ? __uint_as_float(0x7f000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
    dst[index] = __nv_cvt_float_to_fp8(y * mul, __NV_SATFINITE, __NV_E4M3);
    if ((threadIdx.x & 31) == 0) scales[(index) >> 5] = sb;
}

enum class RowsFormat { Plain, Gdp, Sdsa };

// step_kernel for many rows: a row a block of kSplit * kThreads threads (no cluster), slice b of it threads b * kThreads ..
// and the sums in the same order (a slice's warps in order, then the slices in order), so the same bits.
// Plain rows keep their previous layout. Routed rows have a full
// 3,072-wide input and a pair of reads. Their two existing FP32 arrays
// are large enough for the exact input planes of the following matrices.
template <RowsFormat Format>
__global__ void __launch_bounds__(kSplit * kThreads) step_packed_kernel(const StepArgs a) {
    constexpr bool routed = Format != RowsFormat::Plain;
    constexpr int per = routed ? 3 : kPer;
    const int reads = routed ? 2 : a.reads;
    __shared__ float2 part[kSplit][kThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    bk::pdl_wait();
    const int r = blockIdx.x, W = routed ? 3072 : a.width, n = W / kSplit, sl = threadIdx.x / kThreads, tt = threadIdx.x % kThreads;
    const int base = sl * n;
    float* x = a.streams + (size_t) r * kStreams * W;
    float v[kStreams][per];
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const int i = base + tt + k * kThreads;
        if (tt + k * kThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            u = a.update[(size_t) r * W + i];
            if (a.update2) u += a.update2[(size_t) r * W + i];
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = x[(size_t) s * W + i];
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                x[(size_t) s * W + i] = xs;
            }
            v[s][k] = xs;
        }
    }
    bk::pdl_launch_dependents();
    if (reads == 0) return;
    float f[2][kStreams];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
    float o[2][per], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const bool in = tt + k * kThreads < n;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s) t += f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((tt & 31) == 0) part[sl][tt >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (tt == 0) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kThreads / 32; ++w) t.x += part[sl][w].x, t.y += part[sl][w].y;
        slice_sum[sl] = t;
    }
    __syncthreads();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < per; ++k) {
            if (tt + k * kThreads >= n) break;
            const int i = base + tt + k * kThreads;
            const float y = o[j][k] * inv[j] * rd.norm[i];
            if constexpr (routed) {
                const int at = r * W + i, n = gridDim.x * W;
                auto* plane = reinterpret_cast<uint16_t*>(rd.out);
                if (j == 0) {
                    const uint16_t high = bk::bf16_from_f32(y);
                    plane[at] = high;
                    plane[n + at] = __bfloat16_as_ushort(__float2bfloat16_rn(y - bk::f32_from_bf16(high)));
                } else if constexpr (Format == RowsFormat::Gdp) {
                    plane[at] = bk::bf16_from_f32(y);
                    auto* dst = reinterpret_cast<uint8_t*>(plane + n);
                    pack_mx(y, at, dst, dst + n);
                } else {
                    rd.out[at] = y;   // the sparse index still uses the full FP32 row
                }
            } else {
                rd.out[(size_t) r * W + i] = y;
                if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
            }
        }
    }
}

// For the feed-forward input only. All 1,024 lanes cover three full
// 128-wide stripes each. Keep the stream and reduction order identical
// to step_packed_kernel. Each warp then holds one complete MXFP8 group
// for each stripe and can write the codes straight to the input planes.
__global__ void __launch_bounds__(kSplit * kThreads) step_feed_kernel(const StepArgs a, uint8_t* dst) {
    static_assert(kSplit * kThreads * 3 == 3072 && kStreams == 3);
    constexpr int W = 3072;
    __shared__ float part[kSplit][kThreads / 32], slice_sum[kSplit];
    const int r = blockIdx.x, sl = threadIdx.x / kThreads, tt = threadIdx.x % kThreads;
    const int base = sl * (W / kSplit) + tt;
    const int row = r * W;
    float* x = a.streams + row * kStreams;
    float wr[kStreams], ret[kStreams], f[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        if (a.write) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
        f[s] = sigmoidf(a.read[0].logit[s]);
    }
    bk::pdl_wait();
    float val[3], ss = 0.f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = base + k * kThreads;
        float u = 0.f;
        if (a.write) {
            u = a.update[row + i];
            if (a.update2) u += a.update2[row + i];
        }
        float t = 0.f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = x[s * W + i];
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                x[s * W + i] = xs;
            }
            t += f[s] * xs;
        }
        val[k] = t;
        ss += t * t;
    }
    bk::pdl_launch_dependents();
#pragma unroll
    for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    if ((tt & 31) == 0) part[sl][tt >> 5] = ss;
    __syncthreads();
    if (tt == 0) {
        float t = 0.f;
        for (int w = 0; w < kThreads / 32; ++w) t += part[sl][w];
        slice_sum[sl] = t;
    }
    __syncthreads();
    float tot = 0.f;
    for (int b = 0; b < kSplit; ++b) tot += slice_sum[b];
    const float inv = 1.0f / sqrtf(tot / (float) W + a.eps);
    uint8_t* scales = dst + (size_t) gridDim.x * W;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = base + k * kThreads;
        const float y = val[k] * inv * a.read[0].norm[i];
        pack_mx(y, row + i, dst, scales);
    }
}

// y = relu(cap tanh(x / cap))^2 and its q8_1 codes: a warp a block of 32 values
template <bool CodesOnly>
__global__ void relu2_q8_1_kernel(const float* __restrict__ x, float* __restrict__ y, Q81* __restrict__ yq, int64_t n,
                                  float cap) {
    bk::pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n is a multiple of 32: only whole warps return
    const float xi = x[i];
    float r = 0.0f;
    if (xi > 0.0f) {
        const float v = fmaxf(cap * tanhf(xi / cap), 0.0f);
        r = v * v;
    }
    if constexpr (!CodesOnly) y[i] = r;
    q8_1_put(r, yq, i);
}

}  // namespace

void relu2_q8_1(const float* x, float* y, void* yq, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    if (n % 32 != 0) basalt::throw_runtime("mistral5 relu2_q8_1: a multiple of 32 values");
    bk::launch_pdl(y ? relu2_q8_1_kernel<false> : relu2_q8_1_kernel<true>, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (cudaStream_t) stream, x, y,
                   static_cast<Q81*>(yq), n, cap);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 relu2_q8_1: %s", cudaGetErrorString(e));
}

void stream_feed(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                 float max_forget, const float* logit, const float* norm, float eps, int rows, void* planes, void* stream) {
    StepArgs a{streams, update, update2, write, retain, max_forget, eps, 3072, 1, {{logit, norm, nullptr, nullptr}, {}}};
    bk::launch_pdl(step_feed_kernel, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a,
                   static_cast<uint8_t*>(planes));
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess)
        basalt::throw_runtime("mistral5 stream_feed: %s", cudaGetErrorString(ce));
}

void prepare_sdsa_route() {
    cudaFuncAttributes attr{};
    if (const cudaError_t ce = cudaFuncGetAttributes(&attr, step_packed_kernel<RowsFormat::Sdsa>); ce != cudaSuccess)
        basalt::throw_runtime("mistral5 prepare_sdsa_route: %s", cudaGetErrorString(ce));
}

void stream_route(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                  float max_forget, const StreamRead* reads, float eps, int rows, bool gdp, void* stream) {
    StepArgs a{streams, update, update2, write, retain, max_forget, eps, 3072, 2, {reads[0], reads[1]}};
    const auto kernel = gdp ? step_packed_kernel<RowsFormat::Gdp> : step_packed_kernel<RowsFormat::Sdsa>;
    bk::launch_pdl(kernel, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a);
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess)
        basalt::throw_runtime("mistral5 stream_route: %s", cudaGetErrorString(ce));
}


void stream_step(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                 float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width % (kSplit * 32) != 0 || width > kSplit * kThreads * kPer || n_reads < 0 || n_reads > 2 ||
        (write && !update))
        basalt::throw_runtime("mistral5 stream_step: width, reads or update");
    StepArgs a{streams, update, update2, write, retain, max_forget, eps, width, n_reads, {}};
    bool special_out = false;
    bool any_q = false;
    bool aligned_v4 = (width == 3072 || width == 4096) &&
                      ((reinterpret_cast<uintptr_t>(streams) & 15u) == 0u) &&
                      (!write || ((reinterpret_cast<uintptr_t>(update) & 15u) == 0u &&
                                  (!update2 || (reinterpret_cast<uintptr_t>(update2) & 15u) == 0u)));
    for (int j = 0; j < n_reads; ++j) {
        if (reads[j].out_bf16_lo && !reads[j].out_bf16)
            basalt::throw_runtime("mistral5 stream_step: out_bf16_lo requires out_bf16");
        a.read[j] = reads[j];
        special_out = special_out || reads[j].out_bf16 || reads[j].out_bf16_lo || reads[j].out_mx;
        any_q = any_q || (reads[j].out_q != nullptr);
        aligned_v4 = aligned_v4 && ((reinterpret_cast<uintptr_t>(reads[j].norm) & 15u) == 0u) &&
                     (!reads[j].out || (reinterpret_cast<uintptr_t>(reads[j].out) & 15u) == 0u) &&
                     (!reads[j].out_bf16 || (reinterpret_cast<uintptr_t>(reads[j].out_bf16) & 7u) == 0u) &&
                     (!reads[j].out_bf16_lo || (reinterpret_cast<uintptr_t>(reads[j].out_bf16_lo) & 7u) == 0u) &&
                     (!reads[j].out_mx || (reinterpret_cast<uintptr_t>(reads[j].out_mx) & 3u) == 0u);
    }
    const bool use_rows = special_out || rows >= kStepRowsFrom;
    const bool mx_only = n_reads == 1 && reads[0].out_mx && !reads[0].out_bf16 && !reads[0].out_bf16_lo && !reads[0].out &&
                         !reads[0].out_q;
    if (use_rows && aligned_v4 && !any_q) {
        if (width == 3072) {
            if (mx_only)
                bk::launch_pdl(step_rows_v4_kernel<3, true>, dim3((unsigned) rows), dim3(kSplit * 32), 0, (cudaStream_t) stream, a);
            else
                bk::launch_pdl(step_rows_v4_kernel<3, false>, dim3((unsigned) rows), dim3(kSplit * 32), 0, (cudaStream_t) stream, a);
        } else {
            if (mx_only)
                bk::launch_pdl(step_rows_v4_kernel<4, true>, dim3((unsigned) rows), dim3(kSplit * 32), 0, (cudaStream_t) stream, a);
            else
                bk::launch_pdl(step_rows_v4_kernel<4, false>, dim3((unsigned) rows), dim3(kSplit * 32), 0, (cudaStream_t) stream, a);
        }
    } else if (mx_only)
        bk::launch_pdl(step_rows_kernel<true>, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a);
    else if (use_rows)   // a block a row, the same sums in the same order
        bk::launch_pdl(step_rows_kernel<false>, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a);
    else {
        // A cluster a row has the lower latency until its blocks outnumber the card's SMs about twice over, then they queue and
        // a block a row (the same sums in the same order, so the same bits) is the faster.
        int dev = 0;
        const bool have_dev = cudaGetDevice(&dev) == cudaSuccess;
        static bk::SmCountCache<> sms_cache;
        const int sms = have_dev ? sms_cache.get(dev, [](int d, int& out) {
            return cudaDeviceGetAttribute(&out, cudaDevAttrMultiProcessorCount, d) == cudaSuccess;
        }) : 0;
        const bool rows_sat = sms > 1 ? (int64_t) rows * kSplit > 2 * (int64_t) sms : rows >= 256;
        if (rows_sat)
            bk::launch_pdl(step_rows_kernel<false>, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a);
        else {
            auto kernel = width == 3072 ? step_kernel<3072> : step_kernel<0>;
            if (width == 3072 && rows <= 4 && write && retain) {
                if (n_reads == 1 && reads[0].out && reads[0].out_q)
                    kernel = step_narrow_kernel<1>;
                else if (n_reads == 2 && reads[0].out && !reads[0].out_q && reads[1].out && reads[1].out_q)
                    kernel = step_narrow_kernel<2>;
            }
            bk::launch_pdl(kernel, dim3(kSplit, (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, a);
        }
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 stream_step: %s", cudaGetErrorString(e));
}

namespace {

__global__ void __launch_bounds__(256) copy_rows_to_ptrs_kernel(const float* __restrict__ src,
                                                                float* const* __restrict__ dsts, int width) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* s = src + (size_t) r * width;
    float* d = dsts[r];
    if ((width & 3) == 0 && (((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
        const int w4 = width >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(s);
        float4* d4 = reinterpret_cast<float4*>(d);
        for (int i = threadIdx.x; i < w4; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (int i = threadIdx.x; i < width; i += blockDim.x) d[i] = s[i];
    }
}

}  // namespace

void copy_rows_to_ptrs(const float* src, float* const* dsts, int rows, int width, void* stream) {
    if (rows <= 0 || width <= 0) return;
    bk::launch_pdl(copy_rows_to_ptrs_kernel, dim3((unsigned) rows), dim3(256), 0, (cudaStream_t) stream, src, dsts, width);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 copy_rows_to_ptrs: %s", cudaGetErrorString(e));
}

}  // namespace basalt::models::mistral5
