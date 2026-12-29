// src/models/mistral5/kernels/prefill_tp2_ops.cu - TP=2 prefill kernels (SM-balanced gdp_scan_prompt_tp2,
// block-scaled FP8 sliced-AR stream_step_fp8_halves and rms_norm_fp8_halves_kshard).
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/kernels/tp_sync.cuh"
#include "basalt/throw.hpp"
#include "models/mistral5/kernels/prefill_tp2_ops.hpp"
#include "q8_1_put.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 %s: %s", what, cudaGetErrorString(e));
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int kThreads>
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[kThreads / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) tot += part[w];
    return tot;
}

__device__ __forceinline__ float bf16_scale_to_f32(uint16_t sb) {
    return __uint_as_float((uint32_t) sb << 16);
}

__device__ __forceinline__ float q8_to_f32(uint8_t code, float scale) {
    return (float) static_cast<int8_t>(code) * scale;
}

__device__ __forceinline__ float4 q8x4_to_f32x4(uint32_t packed, float scale) {
    const float b0 = (float) static_cast<int8_t>(packed & 0xFFu);
    const float b1 = (float) static_cast<int8_t>((packed >> 8) & 0xFFu);
    const float b2 = (float) static_cast<int8_t>((packed >> 16) & 0xFFu);
    const float b3 = (float) static_cast<int8_t>(packed >> 24);
    return make_float4(b0 * scale, b1 * scale, b2 * scale, b3 * scale);
}

// ---- SM-balanced gdp_scan_prompt_tp2 --------------------------------------------------------------------------------
// Hybrid-producer, batch-staged DeltaProduct prompt scan for TP=2 prefill (sm_120).
// Splitting the producer warp (lane 0: TMA q, lane 1: TMA k, lanes 2..1+RVA: cp.async.cg rec+v) drops TMA ops from
// 6 -> 2/row so producer latency stays hidden behind consumer compute. Batching BatchRows=16 rows per mbarrier
// (Stages=2 double-buffered) cuts mbarrier traffic 16x, and __launch_bounds__(..., 1) + #pragma unroll 8 lets ptxas
// software-pipeline SMEM loads across rows. Bit-exact against gdp_scan_prompt for LanesRow=8.
// Supports BlkWarps = 1, 2, 4 (LanesRow=8, RowsWarp=4) and BlkWarps = 8 (LanesRow=16, RowsWarp=2, BlkRows=16).
constexpr int kScanStages = 2;
constexpr int kScanBatchRows = 16;
constexpr int kScanRec = 16;

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    uint32_t done = 0;
    while (!done)
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 0x989680; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done)
                     : "r"(su32(b)), "r"(parity)
                     : "memory");
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su32(dst)),
                 "l"(src), "r"(bytes), "r"(su32(b))
                 : "memory");
}
__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_noinc(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su32(b)) : "memory");
}

template <int N, int BlkWarps, int LanesRow>
__global__ void __launch_bounds__((BlkWarps + 1) * 32, 1)
gdp_scan_prompt_tp2_kernel(const float* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab,
                           const float* state, float* state_out, int rows, int heads,
                           float* __restrict__ out) {
    constexpr int RowsWarp = 32 / LanesRow;
    constexpr int BlkRows = BlkWarps * RowsWarp;
    constexpr int Chunks = (kGdpK / 4) / LanesRow;
    static_assert(kGdpV % BlkRows == 0 && (kGdpK / 4) % LanesRow == 0, "gdp_scan tiling");
    constexpr int RS = kGdpK * (1 + N) + kScanRec + N * BlkRows;
    constexpr int REC = kGdpK * (1 + N), VOFF = REC + kScanRec;
    constexpr int StageFloats = kScanBatchRows * RS;
    constexpr int RVA = (kScanRec / 4) + N * (BlkRows / 4);
    static_assert(1 + N + N * (N - 1) / 2 + N <= kScanRec && RS % 4 == 0 && (2 + RVA) <= 32, "a row's staging");
    extern __shared__ __align__(16) float stage[];
    uint64_t* full = reinterpret_cast<uint64_t*>(stage + (size_t) kScanStages * StageFloats);
    uint64_t* empty = full + kScanStages;
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5;
    const int part = lane & (LanesRow - 1), rl = lane / LanesRow;
    const int h = blockIdx.x / (kGdpV / BlkRows), v0 = (blockIdx.x % (kGdpV / BlkRows)) * BlkRows;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
    const int cols = qc + kc + heads * N * kGdpV;
    if (threadIdx.x == 0) {
        for (int i = 0; i < kScanStages; ++i) mbar_init(full + i, 2 + RVA), mbar_init(empty + i, BlkWarps);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int full_b = rows / kScanBatchRows;
    if (wl == BlkWarps) {
        if (lane >= 2 + RVA) return;
        if (lane < 2) {
            const float* src = (lane == 0) ? (conv + (size_t) h * kGdpK) : (conv + qc + (size_t) h * N * kGdpK);
            const int dst_off = (lane == 0) ? 0 : kGdpK;
            const uint32_t bytes = (lane == 0) ? (kGdpK * 4) : (N * kGdpK * 4);
            for (int bi = 0; bi < full_b; ++bi) {
                const int sl = bi % kScanStages;
                if (bi >= kScanStages) mbar_wait(empty + sl, ((bi / kScanStages) - 1) & 1);
                float* bdst = stage + (size_t) sl * StageFloats + dst_off;
                mbar_expect(full + sl, (uint32_t) (kScanBatchRows * bytes));
#pragma unroll
                for (int b = 0; b < kScanBatchRows; ++b) {
                    bulk_copy(bdst + (size_t) b * RS, src, bytes, full + sl);
                    src += cols;
                }
            }
            if (full_b * kScanBatchRows < rows) {
                const int sl = full_b % kScanStages;
                if (full_b >= kScanStages) mbar_wait(empty + sl, ((full_b / kScanStages) - 1) & 1);
                const int bn = rows - full_b * kScanBatchRows;
                float* bdst = stage + (size_t) sl * StageFloats + dst_off;
                mbar_expect(full + sl, (uint32_t) (bn * bytes));
                for (int b = 0; b < bn; ++b) {
                    bulk_copy(bdst + (size_t) b * RS, src, bytes, full + sl);
                    src += cols;
                }
            }
        } else {
            const int id = lane - 2;
            const float* src;
            int dst_off;
            int64_t stride;
            if (id < kScanRec / 4) {
                src = ab + (size_t) heads * (1 + N) + (size_t) h * kScanRec + id * 4;
                dst_off = REC + id * 4;
                stride = ld_ab;
            } else {
                const int vv = id - (kScanRec / 4);
                const int j = vv / (BlkRows / 4), vo = (vv % (BlkRows / 4)) * 4;
                src = conv + qc + kc + ((size_t) h * N + j) * kGdpV + v0 + vo;
                dst_off = VOFF + j * BlkRows + vo;
                stride = cols;
            }
            for (int bi = 0; bi < full_b; ++bi) {
                const int sl = bi % kScanStages;
                if (bi >= kScanStages) mbar_wait(empty + sl, ((bi / kScanStages) - 1) & 1);
                float* bdst = stage + (size_t) sl * StageFloats + dst_off;
#pragma unroll
                for (int b = 0; b < kScanBatchRows; ++b) {
                    cp_async16_cg(bdst + (size_t) b * RS, src);
                    src += stride;
                }
                cp_async_mbar_noinc(full + sl);
            }
            if (full_b * kScanBatchRows < rows) {
                const int sl = full_b % kScanStages;
                if (full_b >= kScanStages) mbar_wait(empty + sl, ((full_b / kScanStages) - 1) & 1);
                const int bn = rows - full_b * kScanBatchRows;
                float* bdst = stage + (size_t) sl * StageFloats + dst_off;
                for (int b = 0; b < bn; ++b) {
                    cp_async16_cg(bdst + (size_t) b * RS, src);
                    src += stride;
                }
                cp_async_mbar_noinc(full + sl);
            }
        }
        return;
    }
    const int vl = wl * RowsWarp + rl, v = v0 + vl;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[Chunks * 4];
#pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        const float4 t = *reinterpret_cast<const float4*>(srow + (c * LanesRow + part) * 4);
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    auto do_row = [&](const float* row, int r) {
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int c = 0; c < Chunks; ++c) {
                const float4 k =
                    *reinterpret_cast<const float4*>(row + kGdpK * (j == N ? 0 : 1 + j) + (c * LanesRow + part) * 4);
                acc += s[4 * c] * k.x + s[4 * c + 1] * k.y + s[4 * c + 2] * k.z + s[4 * c + 3] * k.w;
            }
            x[j] = acc;
        }
#pragma unroll
        for (int off = LanesRow / 2; off >= 1; off >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], off);
        constexpr int ScVecs = (N == 4) ? (kScanRec / 4) : 3;
        float sc[ScVecs * 4];
#pragma unroll
        for (int i = 0; i < ScVecs; ++i) {
            const float4 t4 = *reinterpret_cast<const float4*>(row + REC + i * 4);
            sc[4 * i] = t4.x, sc[4 * i + 1] = t4.y, sc[4 * i + 2] = t4.z, sc[4 * i + 3] = t4.w;
        }
        const float decay = sc[0];
        float d[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            d[j] = sc[1 + j] * (row[VOFF + j * BlkRows + vl] - sk);
        }
        float o = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
        if (part == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
#pragma unroll
        for (int c = 0; c < Chunks; ++c) {
            float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (1 + j) + (c * LanesRow + part) * 4);
                a[0] += d[j] * k.x, a[1] += d[j] * k.y, a[2] += d[j] * k.z, a[3] += d[j] * k.w;
            }
            s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
        }
    };
    for (int bi = 0; bi < full_b; ++bi) {
        const int sl = bi % kScanStages;
        mbar_wait(full + sl, (bi / kScanStages) & 1);
        const int r0 = bi * kScanBatchRows;
        const float* bptr = stage + (size_t) sl * StageFloats;
#pragma unroll 8
        for (int b = 0; b < kScanBatchRows; ++b) do_row(bptr + (size_t) b * RS, r0 + b);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + sl);
    }
    if (full_b * kScanBatchRows < rows) {
        const int sl = full_b % kScanStages;
        mbar_wait(full + sl, (full_b / kScanStages) & 1);
        const int r0 = full_b * kScanBatchRows;
        const float* bptr = stage + (size_t) sl * StageFloats;
        for (int b = 0; b < rows - r0; ++b) do_row(bptr + (size_t) b * RS, r0 + b);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + sl);
    }
#pragma unroll
    for (int c = 0; c < Chunks; ++c)
        *reinterpret_cast<float4*>(orow + (c * LanesRow + part) * 4) =
            make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

// ---- stream_step_fp8_halves -----------------------------------------------------------------------------------------
constexpr int kSplit = 8;
constexpr int kStepThreads = 128;
constexpr int kPer = 4;

struct Fp8StepArgs {
    float* streams;
    const uint8_t *lo_codes, *lo_scales, *hi_codes, *hi_scales;
    const float *write, *retain;
    float max_forget, eps;
    int width, reads;
    StreamRead read[2];
};

__global__ void __launch_bounds__(kSplit * kStepThreads) step_fp8_rows_kernel(const Fp8StepArgs a) {
    __shared__ float2 part[kSplit][kStepThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    bk::pdl_wait();
    const int r = blockIdx.x, W = a.width, n = W / kSplit;
    const int sl = threadIdx.x / kStepThreads, tt = threadIdx.x % kStepThreads;
    const int base = sl * n, h = W >> 1, hs = h >> 5;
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
        const int i = base + tt + k * kStepThreads;
        if (tt + k * kStepThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            const int hi_i = i - h;
            const uint8_t code = (i < h) ? a.lo_codes[(size_t) r * h + i] : a.hi_codes[(size_t) r * h + hi_i];
            const uint16_t* sc_p = reinterpret_cast<const uint16_t*>(i < h ? a.lo_scales : a.hi_scales);
            const uint16_t sb = sc_p[(size_t) r * hs + ((i < h ? i : hi_i) >> 5)];
            u = q8_to_f32(code, bf16_scale_to_f32(sb));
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
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
    float o[2][kPer], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const bool in = tt + k * kStepThreads < n;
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
        for (int w = 0; w < kStepThreads / 32; ++w) t.x += part[sl][w].x, t.y += part[sl][w].y;
        slice_sum[sl] = t;
    }
    __syncthreads();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            if (tt + k * kStepThreads >= n) break;
            const int i = base + tt + k * kStepThreads;
            const float y = o[j][k] * inv[j] * rd.norm[i];
            if (rd.out) rd.out[(size_t) r * W + i] = y;
            if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
            if (rd.out_bf16) rd.out_bf16[(size_t) r * W + i] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
        }
    }
}

// Vectorized 4-wide (float4 / uint32_t FP8x4) stream_step_fp8_halves runs via step_pf_v4_kernel in prefill_tp2_step.cuh.

// ---- rms_norm_fp8_halves_kshard -------------------------------------------------------------------------------------
constexpr int kRowThreads = 256;

__global__ void __launch_bounds__(kRowThreads)
rms_norm_fp8_halves_kshard_kernel(const uint8_t* __restrict__ lo_codes, const uint8_t* __restrict__ lo_scales,
                                  const uint8_t* __restrict__ hi_codes, const uint8_t* __restrict__ hi_scales,
                                  const float* __restrict__ norm, int width, int rank, float eps,
                                  uint16_t* __restrict__ out_bf16) {
    bk::pdl_wait();
    const int tid = threadIdx.x;
    const int64_t r = blockIdx.x;
    const int half = width >> 1, nv = width >> 2, nvh = half >> 2, hs = half >> 5;
    const uint32_t* lc = reinterpret_cast<const uint32_t*>(lo_codes + (size_t) r * half);
    const uint16_t* ls = reinterpret_cast<const uint16_t*>(lo_scales) + (size_t) r * hs;
    const uint32_t* hc = reinterpret_cast<const uint32_t*>(hi_codes + (size_t) r * half);
    const uint16_t* hs_p = reinterpret_cast<const uint16_t*>(hi_scales) + (size_t) r * hs;
    const float4* nm4 = reinterpret_cast<const float4*>(norm);
    uint2* dst2 = reinterpret_cast<uint2*>(out_bf16 + (size_t) r * half);
    auto load_x = [&](int v) -> float4 {
        if (v < nvh) return q8x4_to_f32x4(lc[v], bf16_scale_to_f32(ls[v >> 3]));
        const int hv = v - nvh;
        return q8x4_to_f32x4(hc[hv], bf16_scale_to_f32(hs_p[hv >> 3]));
    };
    auto pack = [](float4 v) -> uint2 {
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
        return make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    };
    float ss = 0.f;
    float4 saved = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int v = tid; v < nv; v += kRowThreads) {
        const float4 x = load_x(v);
        if (v == tid) saved = x;
        ss += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    }
    const float inv = rsqrtf(block_sum<kRowThreads>(ss) / (float) width + eps);
    const int my0 = rank * nvh, my1 = my0 + nvh;
    for (int v = tid; v < nv; v += kRowThreads) {
        if (v < my0 || v >= my1) continue;
        const float4 x = (v == tid) ? saved : load_x(v);
        const float4 g = nm4[v];
        dst2[v - my0] = pack(make_float4(x.x * inv * g.x, x.y * inv * g.y, x.z * inv * g.z, x.w * inv * g.w));
    }
}

// Keyed by (device, Householder steps n, BlkWarps slot) so separate kernel instantiations do not share an opt-in cache.
std::atomic<int> g_gdp_scan_tp2_smem[64][5][2];

template <int BlkWarps, int LanesRow>
void launch_gdp_scan_tp2(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out,
                         int rows, const GdpShape& s, float* out, cudaStream_t st) {
    constexpr int RowsWarp = 32 / LanesRow;
    constexpr int BlkRows = BlkWarps * RowsWarp;
    constexpr int kWarpSlot = (BlkWarps == 2) ? 0 : (BlkWarps == 4 ? 1 : -1);
    const dim3 grid((unsigned) (s.heads * (kGdpV / BlkRows)));
    const auto go = [&](auto kernel, int n) {
        const size_t smem =
            (size_t) kScanStages * kScanBatchRows * (kGdpK * (1 + n) + kScanRec + n * BlkRows) * sizeof(float) +
            2 * kScanStages * 8;
        if (smem > 48 * 1024) {
            int dev = 0;
            const bool dev_ok = (cudaGetDevice(&dev) == cudaSuccess) && dev >= 0 && dev < 64 && n >= 1 && n <= 4;
            bool need_set = true;
            if constexpr (kWarpSlot >= 0 && LanesRow == 8) {
                if (dev_ok && (int) smem <= g_gdp_scan_tp2_smem[dev][n][kWarpSlot].load(std::memory_order_acquire))
                    need_set = false;
            }
            if (need_set) {
                if (const cudaError_t e =
                        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
                    e != cudaSuccess)
                    basalt::throw_runtime("mistral5 gdp_scan_prompt_tp2 smem: %s", cudaGetErrorString(e));
                if constexpr (kWarpSlot >= 0 && LanesRow == 8) {
                    if (dev_ok) g_gdp_scan_tp2_smem[dev][n][kWarpSlot].store((int) smem, std::memory_order_release);
                }
            }
        }
        bk::launch_pdl(kernel, grid, dim3((BlkWarps + 1) * 32), smem, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
    };
    switch (s.n) {
        case 1: go(gdp_scan_prompt_tp2_kernel<1, BlkWarps, LanesRow>, 1); break;
        case 2: go(gdp_scan_prompt_tp2_kernel<2, BlkWarps, LanesRow>, 2); break;
        case 3: go(gdp_scan_prompt_tp2_kernel<3, BlkWarps, LanesRow>, 3); break;
        case 4: go(gdp_scan_prompt_tp2_kernel<4, BlkWarps, LanesRow>, 4); break;
        default: basalt::throw_runtime("mistral5 gdp_scan_prompt_tp2: 1 to 4 Householder steps");
    }
}

}  // namespace

void gdp_scan_prompt_tp2(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out,
                         int rows, const GdpShape& s, float* out, void* stream) {
    if (rows <= 0 || s.heads <= 0) return;
    // cp.async.cg requires 16-byte aligned global addresses; fall back to ops.cu baseline for unaligned odd shapes.
    const bool aligned = ((ld_ab & 3) == 0) && (((s.heads * (1 + s.n)) & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(conv) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(ab) & 15) == 0);
    if (!aligned) {
        gdp_scan_prompt(conv, s.conv_cols(), ab, ld_ab, state, state_out, rows, s, out, stream);
        return;
    }
    // One CTA per SM with one consumer warp per sub-partition: two warps per block when the blocks fit a single wave.
    const cudaStream_t st = (cudaStream_t) stream;
    if (s.heads * (kGdpV / 8) <= 70) launch_gdp_scan_tp2<2, 8>(conv, ab, ld_ab, state, state_out, rows, s, out, st);
    else launch_gdp_scan_tp2<4, 8>(conv, ab, ld_ab, state, state_out, rows, s, out, st);
    check("gdp_scan_prompt_tp2");
}

void stream_step_fp8_halves(float* streams, const uint8_t* lo_codes, const uint8_t* lo_scales, const uint8_t* hi_codes,
                            const uint8_t* hi_scales, const float* write, const float* retain, float max_forget,
                            const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width % (kSplit * 32) != 0 || width > kSplit * kStepThreads * kPer || n_reads < 0 || n_reads > 2 || !write ||
        !lo_codes || !lo_scales || !hi_codes || !hi_scales) {
        basalt::throw_runtime("mistral5 stream_step_fp8_halves: width, reads or update");
    }
    bool any_q = false;
    PfStreamRead pr[2];
    for (int j = 0; j < n_reads; ++j) {
        pr[j] = {reads[j], nullptr};
        any_q = any_q || (reads[j].out_q != nullptr);
    }
    if (!any_q && width <= 4096 && (width % 128) == 0) {
        stream_step_fp8_halves_pf(streams, lo_codes, lo_scales, hi_codes, hi_scales, write, retain, max_forget, pr,
                                  n_reads, eps, rows, width, stream);
        return;
    }
    Fp8StepArgs a{streams, lo_codes, lo_scales, hi_codes, hi_scales, write, retain, max_forget, eps, width, n_reads,
                  {}};
    for (int j = 0; j < n_reads; ++j) a.read[j] = reads[j];
    bk::launch_pdl(step_fp8_rows_kernel, dim3((unsigned) rows), dim3(kSplit * kStepThreads), 0, (cudaStream_t) stream,
                   a);
    check("stream_step_fp8_halves");
}

void rms_norm_fp8_halves_kshard(const uint8_t* lo_codes, const uint8_t* lo_scales, const uint8_t* hi_codes,
                                const uint8_t* hi_scales, const float* norm, int rows, int width, int rank, float eps,
                                uint16_t* out_bf16, void* stream) {
    if (rows <= 0) return;
    if (width <= 0 || width % 64 != 0 || !lo_codes || !lo_scales || !hi_codes || !hi_scales || !norm || !out_bf16) {
        basalt::throw_runtime("mistral5 rms_norm_fp8_halves_kshard: invalid arguments");
    }
    bk::launch_pdl(rms_norm_fp8_halves_kshard_kernel, dim3((unsigned) rows), dim3(kRowThreads), 0,
                   (cudaStream_t) stream, lo_codes, lo_scales, hi_codes, hi_scales, norm, width, rank, eps, out_bf16);
    check("rms_norm_fp8_halves_kshard");
}

namespace {

__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// ---- Fused gdp_conv_prep_gram_prompt (TAPS == 4, N == 3) ------------------------------------------------------------
// 4 rows/CTA + float4 V CTAs keeps consecutive row-groups hot in L2 so halo rows reuse cached inputs while streaming.
constexpr int kConvGramRows = 4;

template <bool Aligned>
__global__ void __launch_bounds__(kGdpK)
gdp_conv_prep_gram_prompt_kernel(const float* __restrict__ proj, int64_t ld, const float* __restrict__ w,
                                 const float* __restrict__ state, int cols, int rows, int heads,
                                 float* __restrict__ out, float* __restrict__ in_copy, float* __restrict__ ab,
                                 int64_t ld_ab, const float* __restrict__ a_log, const float* __restrict__ dt_bias) {
    __shared__ __align__(16) float qk_s[2][4][kGdpK];
    bk::pdl_wait();
    const int tid = threadIdx.x;
    const int r0 = blockIdx.y * kConvGramRows;
    const int r1 = min(r0 + kConvGramRows, rows);

    if (blockIdx.x >= (unsigned) heads) {
        if constexpr (Aligned) {
            // V channel CTA: 512 channels/CTA (4 contiguous floats/thread), 4-tap conv + SiLU (no L2-norm).
            const int c0 = heads * 4 * kGdpK + (int) (blockIdx.x - (unsigned) heads) * (kGdpK * 4) + tid * 4;
            if (c0 >= cols) return;
            float wt[4][4], xs[4][3];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 wf = *reinterpret_cast<const float4*>(w + (size_t) (c0 + i) * 4);
                wt[i][0] = wf.x, wt[i][1] = wf.y, wt[i][2] = wf.z, wt[i][3] = wf.w;
            }
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int tt = r0 - 3 + j;
                const float* src = tt >= 0 ? (proj + (size_t) tt * ld + c0) : (state + (size_t) (3 + tt) * cols + c0);
                const float4 v = *reinterpret_cast<const float4*>(src);
                xs[0][j] = v.x, xs[1][j] = v.y, xs[2][j] = v.z, xs[3][j] = v.w;
            }
            for (int r = r0; r < r1; ++r) {
                const float4 cv = *reinterpret_cast<const float4*>(proj + (size_t) r * ld + c0);
                if (in_copy) *reinterpret_cast<float4*>(in_copy + (size_t) r * cols + c0) = cv;
                const float cur[4] = {cv.x, cv.y, cv.z, cv.w};
                float y[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float acc = wt[i][0] * xs[i][0] + wt[i][1] * xs[i][1] + wt[i][2] * xs[i][2] + wt[i][3] * cur[i];
                    xs[i][0] = xs[i][1], xs[i][1] = xs[i][2], xs[i][2] = cur[i];
                    y[i] = acc / (1.0f + expf(-acc));
                }
                *reinterpret_cast<float4*>(out + (size_t) r * cols + c0) = make_float4(y[0], y[1], y[2], y[3]);
            }
        } else {
            // Unaligned V channel CTA: 128 channels/CTA, scalar 4-tap conv + SiLU.
            const int c = heads * 4 * kGdpK + (int) (blockIdx.x - (unsigned) heads) * kGdpK + tid;
            if (c >= cols) return;
            float wt[4], xs[3];
#pragma unroll
            for (int j = 0; j < 4; ++j) wt[j] = w[(size_t) c * 4 + j];
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int tt = r0 - 3 + j;
                xs[j] = tt >= 0 ? proj[(size_t) tt * ld + c] : state[(size_t) (3 + tt) * cols + c];
            }
            for (int r = r0; r < r1; ++r) {
                const float cur = proj[(size_t) r * ld + c];
                const float acc = wt[0] * xs[0] + wt[1] * xs[1] + wt[2] * xs[2] + wt[3] * cur;
                if (in_copy) in_copy[(size_t) r * cols + c] = cur;
                xs[0] = xs[1], xs[1] = xs[2], xs[2] = cur;
                out[(size_t) r * cols + c] = acc / (1.0f + expf(-acc));
            }
        }
        return;
    }

    // Q/K + Gram CTA: 4 warps (warp 0 = q, warps 1..3 = k0..k2), 4 contiguous floats/lane.
    const int h = (int) blockIdx.x;
    const int wl = tid >> 5, lane = tid & 31;
    const int vec = (wl == 0) ? h : (heads + h * 3 + (wl - 1));
    const int c0 = vec * kGdpK + lane * 4;
    float wt[4][4], xs[4][3];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (Aligned) {
            const float4 wf = *reinterpret_cast<const float4*>(w + (size_t) (c0 + i) * 4);
            wt[i][0] = wf.x, wt[i][1] = wf.y, wt[i][2] = wf.z, wt[i][3] = wf.w;
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) wt[i][j] = w[(size_t) (c0 + i) * 4 + j];
        }
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int tt = r0 - 3 + j;
        const float* src = tt >= 0 ? (proj + (size_t) tt * ld + c0) : (state + (size_t) (3 + tt) * cols + c0);
        if constexpr (Aligned) {
            const float4 v = *reinterpret_cast<const float4*>(src);
            xs[0][j] = v.x, xs[1][j] = v.y, xs[2][j] = v.z, xs[3][j] = v.w;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) xs[i][j] = src[i];
        }
    }
    float al_exp = 0.f, db = 0.f;
    if (wl == 0) {
        al_exp = expf(a_log[h]);
        db = dt_bias[h];
    }
    for (int r = r0; r < r1; ++r) {
        const int sl = r & 1;
        float cur[4];
        if constexpr (Aligned) {
            const float4 cv = *reinterpret_cast<const float4*>(proj + (size_t) r * ld + c0);
            cur[0] = cv.x, cur[1] = cv.y, cur[2] = cv.z, cur[3] = cv.w;
            if (in_copy) *reinterpret_cast<float4*>(in_copy + (size_t) r * cols + c0) = cv;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                cur[i] = proj[(size_t) r * ld + c0 + i];
                if (in_copy) in_copy[(size_t) r * cols + c0 + i] = cur[i];
            }
        }
        float y[4], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float acc = wt[i][0] * xs[i][0] + wt[i][1] * xs[i][1] + wt[i][2] * xs[i][2] + wt[i][3] * cur[i];
            xs[i][0] = xs[i][1], xs[i][1] = xs[i][2], xs[i][2] = cur[i];
            y[i] = acc / (1.0f + expf(-acc));
            ss += y[i] * y[i];
        }
        const float inv = 1.0f / sqrtf(warp_sum(ss) + 1e-6f);
        const float4 yf = make_float4(y[0] * inv, y[1] * inv, y[2] * inv, y[3] * inv);
        if constexpr (Aligned) {
            *reinterpret_cast<float4*>(out + (size_t) r * cols + c0) = yf;
        } else {
            out[(size_t) r * cols + c0 + 0] = yf.x;
            out[(size_t) r * cols + c0 + 1] = yf.y;
            out[(size_t) r * cols + c0 + 2] = yf.z;
            out[(size_t) r * cols + c0 + 3] = yf.w;
        }
        *reinterpret_cast<float4*>(qk_s[sl][wl] + lane * 4) = yf;
        __syncthreads();
        if (wl == 0) {
            const float4 qv = *reinterpret_cast<const float4*>(qk_s[sl][0] + lane * 4);
            const float4 k0 = *reinterpret_cast<const float4*>(qk_s[sl][1] + lane * 4);
            const float4 k1 = *reinterpret_cast<const float4*>(qk_s[sl][2] + lane * 4);
            const float4 k2 = *reinterpret_cast<const float4*>(qk_s[sl][3] + lane * 4);
            const float d01 = warp_sum(k0.x * k1.x + k0.y * k1.y + k0.z * k1.z + k0.w * k1.w);
            const float d02 = warp_sum(k0.x * k2.x + k0.y * k2.y + k0.z * k2.z + k0.w * k2.w);
            const float d12 = warp_sum(k1.x * k2.x + k1.y * k2.y + k1.z * k2.z + k1.w * k2.w);
            const float d0q = warp_sum(k0.x * qv.x + k0.y * qv.y + k0.z * qv.z + k0.w * qv.w);
            const float d1q = warp_sum(k1.x * qv.x + k1.y * qv.y + k1.z * qv.z + k1.w * qv.w);
            const float d2q = warp_sum(k2.x * qv.x + k2.y * qv.y + k2.z * qv.z + k2.w * qv.w);
            float* abr = ab + (size_t) r * ld_ab;
            float val = 0.f;
            if (lane < 4) {
                const int idx = (lane == 0) ? h : (heads + h * 3 + lane - 1);
                const float raw = abr[idx];
                val = (lane == 0) ? expf(-al_exp * softplusf(raw + db)) : (1.0f / (1.0f + expf(-raw)));
                abr[idx] = val;
            }
            if (lane < 16) {
                float rv = val;
                if (lane == 4) rv = d01;
                else if (lane == 5) rv = d02;
                else if (lane == 6) rv = d12;
                else if (lane == 7) rv = d0q;
                else if (lane == 8) rv = d1q;
                else if (lane == 9) rv = d2q;
                else if (lane >= 10) rv = 0.f;
                abr[(size_t) heads * 4 + (size_t) h * 16 + lane] = rv;
            }
        }
    }
}

// ---- Fused gdp_gate_norm_mxfp8 --------------------------------------------------------------------------------------
constexpr int kGateNormWarps = 8;

__device__ __forceinline__ void mxfp8_scale_inv(float amax, uint8_t& sb, float& inv) {
    sb = 0u;
    inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
}

__global__ void __launch_bounds__(kGateNormWarps * 32)
gdp_gate_norm_mxfp8_kernel(const float* __restrict__ x, const float* __restrict__ gate, int64_t ld,
                           const float* __restrict__ w, float eps, int rows, int heads, uint8_t* __restrict__ codes,
                           uint8_t* __restrict__ scales) {
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int h = (int) blockIdx.x;
    const int r = (int) blockIdx.y * kGateNormWarps + warp;
    if (r >= rows) return;
    const float wn0 = w[h * kGdpV + lane];
    const float wn1 = w[h * kGdpV + lane + 32];
    const float* xr = x + ((size_t) r * heads + h) * kGdpV;
    const float* gr = gate + (size_t) r * ld + (size_t) h * kGdpV;
    const float g0 = gr[lane], g1 = gr[lane + 32];
    const float t0 = xr[lane] * (g0 / (1.0f + expf(-g0)));
    const float t1 = xr[lane + 32] * (g1 / (1.0f + expf(-g1)));
    float ss = __fmul_rn(t0, t0);
    ss = __fmaf_rn(t1, t1, ss);
    const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kGdpV + eps);
    float v0 = __fmul_rn(__fmul_rn(t0, inv), wn0);
    float v1 = __fmul_rn(__fmul_rn(t1, inv), wn1);
    float amax0 = fabsf(v0), amax1 = fabsf(v1);
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) {
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, m));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, m));
    }
    uint8_t sb0, sb1;
    float qinv0, qinv1;
    mxfp8_scale_inv(amax0, sb0, qinv0);
    mxfp8_scale_inv(amax1, sb1, qinv1);
    const float s0 = v0 * qinv0, s1 = v1 * qinv1;
    const float s0n = __shfl_down_sync(0xffffffffu, s0, 1);
    const float s1n = __shfl_down_sync(0xffffffffu, s1, 1);
    if ((lane & 1) == 0) {
        uint8_t* cr = codes + ((size_t) r * heads + h) * kGdpV;
        *reinterpret_cast<uint16_t*>(cr + lane) =
            (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(s0, s0n), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint16_t*>(cr + 32 + lane) =
            (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(s1, s1n), __NV_SATFINITE, __NV_E4M3);
    }
    if (lane == 0) {
        *reinterpret_cast<uint16_t*>(scales + ((size_t) r * heads + h) * 2) =
            (uint16_t) sb0 | ((uint16_t) sb1 << 8);
    }
}

__device__ __forceinline__ float idx_warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float idx_pow2_scale(float amax) {
    const float s = amax / 448.0f;
    if (s == 0.0f) return 0.0f;
    const uint32_t b = __float_as_uint(s);
    return __uint_as_float((b + 0x7FFFFFu) & 0x7F800000u);
}
__device__ __forceinline__ uint8_t idx_to_e4m3(float x) {
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float idx_from_e4m3(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return (float) v;
}

__global__ void idx_prepare_pack_kernel(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                        const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                        int heads, float head_scale, uint8_t* __restrict__ packed) {
    bk::pdl_wait();
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint8_t* dst = packed + (size_t) r * (size_t) kSpIdxPackBytes;
    if (w == 0) {
        const float* x = kw + (size_t) r * ld_kw;
        float v[4], s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = x[lane + 32 * i];
            s += v[i];
        }
        const float mean = warp_sum(s) / (float) kIdxDim;
        float var = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) var += (v[i] - mean) * (v[i] - mean);
        const float inv = 1.0f / sqrtf(warp_sum(var) / (float) kIdxDim + eps);
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = (v[i] - mean) * inv * kn[lane + 32 * i] + kb[lane + 32 * i];
            a = fmaxf(a, fabsf(v[i]));
        }
        const float sc = idx_pow2_scale(idx_warp_max(a));
        const float qinv = sc == 0.0f ? 0.0f : 1.0f / sc;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = idx_to_e4m3(v[i] * qinv);
        if (lane == 0) *reinterpret_cast<float*>(dst + kIdxDim) = sc;
        if (lane < 3) reinterpret_cast<uint32_t*>(dst + 132)[lane] = 0u;
        if (lane >= heads && lane < 4) reinterpret_cast<float*>(dst + 144)[lane] = 0.0f;
        for (int uh = heads; uh < 4; ++uh)
            reinterpret_cast<uint32_t*>(dst + 160 + (size_t) uh * kIdxDim)[lane] = 0u;
        return;
    }
    const int h = w - 1;
    if (h >= heads) return;
    const float* x = q + ((size_t) r * heads + h) * kIdxDim;
    float v[4], a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = x[lane + 32 * i];
        a = fmaxf(a, fabsf(v[i]));
    }
    const float s = idx_pow2_scale(idx_warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
    uint8_t* qd = dst + 160 + (size_t) h * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) qd[lane + 32 * i] = idx_to_e4m3(v[i] * inv);
    if (lane == 0) reinterpret_cast<float*>(dst + 144)[h] = kw[(size_t) r * ld_kw + kIdxDim + h] * s * head_scale;
}

__global__ void idx_prepare_unpack_kernel(const uint8_t* __restrict__ packed, const int32_t* __restrict__ pos,
                                          int heads, uint8_t* __restrict__ idx, int64_t cs,
                                          float* __restrict__ qf, float* __restrict__ qw, int idx_shard_rank) {
    bk::pdl_wait();
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint8_t* src = packed + (size_t) r * (size_t) kSpIdxPackBytes;
    if (w == 0) {
        const int32_t p = pos[r];
        if (idx_shard_rank >= 0 && (p & 1) != idx_shard_rank) return;
        const int64_t lp = idx_shard_rank < 0 ? (int64_t) p : (int64_t) (p >> 1);
        uint8_t* row = idx + (size_t) lp * cs;
        reinterpret_cast<uint32_t*>(row)[lane] = reinterpret_cast<const uint32_t*>(src)[lane];
        if (lane == 0) *reinterpret_cast<float*>(row + kIdxDim) = *reinterpret_cast<const float*>(src + kIdxDim);
        return;
    }
    const int h = w - 1;
    if (h >= heads) return;
    const uint8_t* qs = src + 160 + (size_t) h * kIdxDim;
    float* o = qf + ((size_t) r * heads + h) * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) o[lane + 32 * i] = idx_from_e4m3(qs[lane + 32 * i]);
    if (lane == 0) qw[(size_t) r * heads + h] = reinterpret_cast<const float*>(src + 144)[h];
}

constexpr int kCountThreads = 256;

__global__ void __launch_bounds__(kCountThreads) add_expert_counts_kernel(const int32_t* __restrict__ bounds, int n_expert,
                                                                          int32_t* __restrict__ counts) {
    const int e = (int) (blockIdx.x * kCountThreads + threadIdx.x);
    if (e < n_expert) counts[e] += bounds[e + 1] - bounds[e];
}

}  // namespace

bool clear_expert_counts(int32_t* counts, int64_t n, void* stream) {
    return cudaMemsetAsync(counts, 0, (size_t) n * sizeof(int32_t), (cudaStream_t) stream) == cudaSuccess;
}

void add_expert_counts(const int32_t* bounds, int n_expert, int32_t* counts, void* stream) {
    if (n_expert <= 0) return;
    add_expert_counts_kernel<<<(unsigned) ((n_expert + kCountThreads - 1) / kCountThreads), kCountThreads, 0,
                               (cudaStream_t) stream>>>(bounds, n_expert, counts);
    check("add_expert_counts");
}

void idx_prepare_pack(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias,
                      float eps, int rows, int heads, float head_scale, uint8_t* packed, void* stream) {
    if (rows <= 0) return;
    if (heads < 0 || heads > 4) basalt::throw_runtime("mistral5 idx_prepare_pack: heads must be 0..4");
    bk::launch_pdl(idx_prepare_pack_kernel, dim3(rows), dim3(32 * (heads + 1)), 0, (cudaStream_t) stream, q, kw, ld_kw,
                   k_norm, k_bias, eps, heads, head_scale, packed);
    check("idx_prepare_pack");
}

void idx_prepare_unpack(const uint8_t* packed, const int32_t* pos, int rows, int heads, const SdsaCache& c,
                        float* qf, float* qw, void* stream, int idx_shard_rank) {
    if (rows <= 0) return;
    if (heads < 0 || heads > 4) basalt::throw_runtime("mistral5 idx_prepare_unpack: heads must be 0..4");
    const int64_t cs = idx_stride(c);
    bk::launch_pdl(idx_prepare_unpack_kernel, dim3(rows), dim3(32 * (heads + 1)), 0, (cudaStream_t) stream, packed, pos,
                   heads, c.idx, cs, qf, qw, idx_shard_rank);
    check("idx_prepare_unpack");
}

void gdp_conv_prep_gram_prompt(const float* proj, int64_t ld, const float* w, const float* state, int rows,
                               const GdpShape& s, float* out, float* in_copy, float* ab, int64_t ld_ab,
                               const float* a_log, const float* dt_bias, void* stream) {
    if (rows <= 0 || s.heads <= 0) return;
    if (s.conv != 4 || s.n != 3 || ld_ab < (int64_t) s.heads * (1 + s.n + s.rec_n())) {
        gdp_conv_prep(proj, ld, w, state, rows, s, out, in_copy, ab, ld_ab, a_log, dt_bias, stream);
        gdp_gram(out, s.conv_cols(), ab, ld_ab, rows, s, stream);
        return;
    }
    const int cols = s.conv_cols();
    const bool aligned = ((ld & 3) == 0) && ((cols & 3) == 0) && ((reinterpret_cast<uintptr_t>(proj) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(w) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(state) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(out) & 15) == 0) &&
                         (!in_copy || (reinterpret_cast<uintptr_t>(in_copy) & 15) == 0);
    const int v_tile = aligned ? (kGdpK * 4) : kGdpK;
    const int v_ctas = (s.v_cols() + v_tile - 1) / v_tile;
    const dim3 grid((unsigned) (s.heads + v_ctas), (unsigned) ((rows + kConvGramRows - 1) / kConvGramRows));
    if (aligned) {
        bk::launch_pdl(gdp_conv_prep_gram_prompt_kernel<true>, grid, dim3(kGdpK), 0, (cudaStream_t) stream, proj, ld, w,
                       state, cols, rows, s.heads, out, in_copy, ab, ld_ab, a_log, dt_bias);
    } else {
        bk::launch_pdl(gdp_conv_prep_gram_prompt_kernel<false>, grid, dim3(kGdpK), 0, (cudaStream_t) stream, proj, ld,
                       w, state, cols, rows, s.heads, out, in_copy, ab, ld_ab, a_log, dt_bias);
    }
    check("gdp_conv_prep_gram_prompt");
}

void gdp_gate_norm_mxfp8(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows,
                         const GdpShape& s, void* act, void* stream) {
    if (rows <= 0 || s.heads <= 0) return;
    if (!x || !gate || !w || !act) basalt::throw_runtime("mistral5 gdp_gate_norm_mxfp8: null pointer");
    const int64_t cols = (int64_t) s.heads * kGdpV;
    uint8_t* codes = static_cast<uint8_t*>(act);
    uint8_t* scales = codes + (((size_t) rows * (size_t) cols + 15) & ~(size_t) 15);
    const dim3 grid((unsigned) s.heads, (unsigned) ((rows + kGateNormWarps - 1) / kGateNormWarps));
    bk::launch_pdl(gdp_gate_norm_mxfp8_kernel, grid, dim3(kGateNormWarps * 32), 0, (cudaStream_t) stream, x, gate, ld, w,
                   eps, rows, s.heads, codes, scales);
    check("gdp_gate_norm_mxfp8");
}

__global__ void __launch_bounds__(32)
tp_barrier_kernel(uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                  const uint32_t* abort_flag, uint32_t* timeout_flag) {
    bk::pdl_wait();
    if (threadIdx.x == 0) {
        const uint64_t ep = *my_epoch + 1;
        *my_epoch = ep;
        __threadfence_system();
        bk::tp_detail::st_release_sys_u64(peer_sig, ep);
        bk::tp_detail::spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
    }
}

void tp_barrier(const basalt::kernels::TpSync& sync, void* stream) {
    if (!sync.my_epoch || !sync.my_sig || !sync.peer_sig)
        basalt::throw_runtime("mistral5 tp_barrier: uninitialized TpSync");
    bk::launch_pdl(tp_barrier_kernel, dim3(1), dim3(32), 0, (cudaStream_t) stream, sync.my_epoch, sync.my_sig,
                   sync.peer_sig, sync.d_abort, sync.d_timeout);
    check("tp_barrier");
}

}  // namespace basalt::models::mistral5

#include "models/mistral5/kernels/prefill_tp2_step.cuh"
