// src/models/mistral5/kernels/tp_ar_wire.cuh - the decode all-reduce of a residual update, folded into the stream step
// (tp_ar_stream_step), with the partial sent over the wire as BF16 (P2P) or FP32 (host link).
//
// Part of tp_ops.cu: it is included there after the exchange helpers (SyncArgs, next_epoch, exchange_signal,
// exchange_wait, pair_sum) and opens the same anonymous namespace. It has no host code.
//
// Rank identity: each rank sums decode(encode(its own partial)) and decode(the peer's wire), rank 0's first, so both
// ranks add the same two FP32 values in the same order and hold the same bits, whatever the wire.
//
// The wire, in the peer's FP32 slot (a row's FP32 size or less, so the inbox needs no more room):
//   kWireF32  a row is W floats (16 B a thread);
//   kWireBF16 a row is W bf16, round to nearest even (8 B a thread).
#pragma once

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/kernels/tp_sync.cuh"
#include "basalt/models/mistral5/kernels.hpp"
#include "q8_1_put.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

constexpr int kWireF32 = 0, kWireBF16 = 1;

__device__ __forceinline__ void st_wt_v2_u32(uint2* p, uint2 v) {
    asm volatile("st.global.wt.v2.u32 [%0], {%1, %2};" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ uint2 ld_cg_v2_u32(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint2 wire_bf16_pack(float4 v) {
    const uint32_t a = __bfloat16_as_ushort(__float2bfloat16_rn(v.x)), b = __bfloat16_as_ushort(__float2bfloat16_rn(v.y));
    const uint32_t c = __bfloat16_as_ushort(__float2bfloat16_rn(v.z)), d = __bfloat16_as_ushort(__float2bfloat16_rn(v.w));
    return make_uint2(a | b << 16, c | d << 16);
}
__device__ __forceinline__ float4 wire_bf16_unpack(uint2 p) {
    return make_float4(__uint_as_float(p.x << 16), __uint_as_float(p.x & 0xffff0000u), __uint_as_float(p.y << 16),
                       __uint_as_float(p.y & 0xffff0000u));
}

// Push this thread's 4 values of row r into the peer's slot and return what the peer will decode of them.
template <int kWire>
__device__ __forceinline__ float4 wire_push(float4 u, char* peer_slot, int r, int W, int tid) {
    if constexpr (kWire == kWireF32) {
        st_wt_v4_f32(reinterpret_cast<float4*>(peer_slot + (size_t) r * W * 4) + tid, u);
        return u;
    } else {
        const uint2 p = wire_bf16_pack(u);
        st_wt_v2_u32(reinterpret_cast<uint2*>(peer_slot + (size_t) r * W * 2) + tid, p);
        return wire_bf16_unpack(p);
    }
}

// The peer's 4 values of row r from our slot (after the exchange).
template <int kWire>
__device__ __forceinline__ float4 wire_pull(const char* my_slot, int r, int W, int tid) {
    if constexpr (kWire == kWireF32) {
        return ld_cg_v4_f32(reinterpret_cast<const float4*>(my_slot + (size_t) r * W * 4) + tid);
    } else {
        return wire_bf16_unpack(ld_cg_v2_u32(reinterpret_cast<const uint2*>(my_slot + (size_t) r * W * 2) + tid));
    }
}

__device__ __forceinline__ float tp_sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

struct TpStepArgs {
    float* streams;
    const float *update, *update2, *write, *retain;
    float max_forget, eps;
    int width, reads;
    StreamRead read[2];
};

// 8 consecutive lanes hold 8 x 4 = 32 consecutive floats = 1 exact Q81 block.
__device__ __forceinline__ void q8_1_put4(float4 y, Q81* qrow, int tid) {
    float amax = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
    float sum = (y.x + y.y) + (y.z + y.w);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
    Q81& dst = qrow[tid >> 3];
    const int base = (tid & 7) << 2;
    dst.qs[base + 0] = basalt::kernels::q8_1_quant(y.x, d, amax);
    dst.qs[base + 1] = basalt::kernels::q8_1_quant(y.y, d, amax);
    dst.qs[base + 2] = basalt::kernels::q8_1_quant(y.z, d, amax);
    dst.qs[base + 3] = basalt::kernels::q8_1_quant(y.w, d, amax);
    if ((tid & 7) == 0) dst.ds = basalt::kernels::q8_1_ds(d, sum);
}

// A block per row, a thread per kVec x 4 columns: vector v = tid + q * blockDim.x for q < kVec (width % (128 kVec) == 0,
// so every warp holds whole 32-value blocks).
template <int kWire, bool kMulti, bool kP2P, bool kHasU2, int kVec>
__global__ void __launch_bounds__(1024) tp_ar_stream_step_kernel(const TpStepArgs a, SyncArgs sa) {
    basalt::kernels::pdl_wait();
    __shared__ uint64_t s_ep;
    __shared__ float2 part[32];
    __shared__ float2 tot;
    const int tid = threadIdx.x;
    const int r = blockIdx.x;
    const int W = a.width, nv = W >> 2;
    int vi[kVec];
#pragma unroll
    for (int q = 0; q < kVec; ++q) vi[q] = tid + q * (int) blockDim.x;
    if (tid == 0) s_ep = next_epoch<kMulti>(sa.my_epoch);
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = (int) (ep & (basalt::kernels::TpSync::kSlots - 1));
    char* peer_slot = reinterpret_cast<char*>(sa.peer_recv + (size_t) slot * sa.stride);
    const char* my_slot = reinterpret_cast<const char*>(sa.my_recv + (size_t) slot * sa.stride);

    float4 u[kVec];
#pragma unroll
    for (int q = 0; q < kVec; ++q) {
        u[q] = reinterpret_cast<const float4*>(a.update + (size_t) r * W)[vi[q]];
        if constexpr (kHasU2) u[q] = add4(u[q], reinterpret_cast<const float4*>(a.update2 + (size_t) r * W)[vi[q]]);
        u[q] = wire_push<kWire>(u[q], peer_slot, r, W, vi[q]);
    }
    __syncthreads();
    uint32_t arrived = 0u;
    if (tid == 0) arrived = exchange_signal<kMulti>(ep, sa.my_epoch, sa.peer_sig, sa.arrive_cnt);

    // Preload gates, residual streams, and next-read norms while peer writes and signal are in flight.
    float wr[kStreams], ret[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        wr[s] = 2.0f * tp_sigmoidf(a.write[s]);
        ret[s] = 1.0f - a.max_forget * tp_sigmoidf(-a.retain[s]);
    }
    float4* xr = reinterpret_cast<float4*>(a.streams + (size_t) r * kStreams * W);
    float4 xv[kVec][kStreams];
#pragma unroll
    for (int q = 0; q < kVec; ++q)
#pragma unroll
        for (int s = 0; s < kStreams; ++s) xv[q][s] = xr[(size_t) s * nv + vi[q]];
    float f[2][kStreams];
    float4 nrm[kVec][2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j < a.reads) {
#pragma unroll
            for (int s = 0; s < kStreams; ++s) f[j][s] = tp_sigmoidf(a.read[j].logit[s]);
#pragma unroll
            for (int q = 0; q < kVec; ++q) nrm[q][j] = reinterpret_cast<const float4*>(a.read[j].norm)[vi[q]];
        } else {
#pragma unroll
            for (int s = 0; s < kStreams; ++s) f[j][s] = 0.f;
#pragma unroll
            for (int q = 0; q < kVec; ++q) nrm[q][j] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }

    // Trigger dependent pre-PDL weight preloads before the P2P wait so the next GEMV overlaps the exchange.
    basalt::kernels::pdl_launch_dependents();
    const bool failed = tid == 0 &&
        !exchange_wait<kMulti, kP2P>(ep, arrived, sa.my_sig, sa.local_ready, sa.abort_flag, sa.timeout_flag);
    if (__syncthreads_or(failed)) return;

#pragma unroll
    for (int q = 0; q < kVec; ++q) {
        u[q] = pair_sum(sa.rank, u[q], wire_pull<kWire>(my_slot, r, W, vi[q]));
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            xv[q][s].x = xv[q][s].x * ret[s] + u[q].x * wr[s];
            xv[q][s].y = xv[q][s].y * ret[s] + u[q].y * wr[s];
            xv[q][s].z = xv[q][s].z * ret[s] + u[q].z * wr[s];
            xv[q][s].w = xv[q][s].w * ret[s] + u[q].w * wr[s];
            xr[(size_t) s * nv + vi[q]] = xv[q][s];
        }
    }
    if (a.reads == 0) return;

    float4 ov[kVec][2];
    float ss[2] = {0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j < a.reads) {
#pragma unroll
            for (int q = 0; q < kVec; ++q) {
                float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    t.x += f[j][s] * xv[q][s].x;
                    t.y += f[j][s] * xv[q][s].y;
                    t.z += f[j][s] * xv[q][s].z;
                    t.w += f[j][s] * xv[q][s].w;
                }
                ov[q][j] = t;
                ss[j] = q == 0 ? sq4(t) : ss[j] + sq4(t);
            }
        } else {
#pragma unroll
            for (int q = 0; q < kVec; ++q) ov[q][j] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o);
    }
    if ((tid & 31) == 0) part[tid >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (tid == 0) {
        float2 t = make_float2(0.f, 0.f);
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) t.x += part[w].x, t.y += part[w].y;
        tot = t;
    }
    __syncthreads();
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int q = 0; q < kVec; ++q) {
            const float4 y = make_float4(ov[q][j].x * inv[j] * nrm[q][j].x, ov[q][j].y * inv[j] * nrm[q][j].y,
                                         ov[q][j].z * inv[j] * nrm[q][j].z, ov[q][j].w * inv[j] * nrm[q][j].w);
            reinterpret_cast<float4*>(rd.out + (size_t) r * W)[vi[q]] = y;
            if (rd.out_q) q8_1_put4(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W >> 5), vi[q]);
        }
    }
}

// Fused MTP FFN all-reduce + residual add + RMSNorm (+ optional Q8_1 quantization): 1 block/row, W / (4 kVec) threads,
// vector v = tid + q * blockDim.x for q < kVec.
template <bool kMulti, bool kP2P, int kVec>
__global__ void __launch_bounds__(1024)
tp_mtp_ffn_ar_norm_kernel(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ res,
                          const float* __restrict__ norm, float eps, int W, float* __restrict__ out,
                          void* __restrict__ out_q, SyncArgs sa) {
    basalt::kernels::pdl_wait();
    __shared__ uint64_t s_ep;
    __shared__ float part[32];
    __shared__ float tot;
    const int tid = threadIdx.x;
    const int r = blockIdx.x;
    int vi[kVec];
#pragma unroll
    for (int q = 0; q < kVec; ++q) vi[q] = tid + q * (int) blockDim.x;
    if (tid == 0) s_ep = next_epoch<kMulti>(sa.my_epoch);
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = (int) (ep & (basalt::kernels::TpSync::kSlots - 1));
    float4* peer_v = reinterpret_cast<float4*>(sa.peer_recv + (size_t) slot * sa.stride + (size_t) r * W);
    const float4* my_v = reinterpret_cast<const float4*>(sa.my_recv + (size_t) slot * sa.stride + (size_t) r * W);

    const size_t off = (size_t) r * W;
    float4 loc[kVec];
#pragma unroll
    for (int q = 0; q < kVec; ++q) {
        loc[q] = add4(reinterpret_cast<const float4*>(a + off)[vi[q]], reinterpret_cast<const float4*>(b + off)[vi[q]]);
        st_wt_v4_f32(peer_v + vi[q], loc[q]);
    }
    __syncthreads();
    uint32_t arrived = 0u;
    if (tid == 0) arrived = exchange_signal<kMulti>(ep, sa.my_epoch, sa.peer_sig, sa.arrive_cnt);

    // Preload residual and norm weights while the P2P write & peer signal fly.
    float4 rv[kVec], nm[kVec];
#pragma unroll
    for (int q = 0; q < kVec; ++q) {
        rv[q] = reinterpret_cast<const float4*>(res + off)[vi[q]];
        nm[q] = reinterpret_cast<const float4*>(norm)[vi[q]];
    }

    basalt::kernels::pdl_launch_dependents();
    const bool failed = tid == 0 &&
        !exchange_wait<kMulti, kP2P>(ep, arrived, sa.my_sig, sa.local_ready, sa.abort_flag, sa.timeout_flag);
    if (__syncthreads_or(failed)) return;

    float4 x[kVec];
    float ss = 0.f;
#pragma unroll
    for (int q = 0; q < kVec; ++q) {
        x[q] = add4(rv[q], pair_sum(sa.rank, loc[q], ld_cg_v4_f32(my_v + vi[q])));
        ss = q == 0 ? sq4(x[q]) : ss + sq4(x[q]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) part[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float t = 0.f;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) t += part[w];
        tot = t;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(tot / (float) W + eps);
#pragma unroll
    for (int q = 0; q < kVec; ++q) {
        const float4 y = make_float4(x[q].x * inv * nm[q].x, x[q].y * inv * nm[q].y, x[q].z * inv * nm[q].z,
                                     x[q].w * inv * nm[q].w);
        reinterpret_cast<float4*>(out + off)[vi[q]] = y;
        if (out_q) q8_1_put4(y, static_cast<Q81*>(out_q) + (size_t) r * (W >> 5), vi[q]);
    }
}

// The float4 a thread of a row's fused block takes (whole 32-value blocks a warp, at most 1,024 threads), 0 for a width
// those kernels do not take.
int fused_row_vecs(int width) { return width % 128 == 0 && width <= 4096 ? 1 : width % 256 == 0 && width <= 8192 ? 2 : 0; }

}  // namespace
}  // namespace basalt::models::mistral5
