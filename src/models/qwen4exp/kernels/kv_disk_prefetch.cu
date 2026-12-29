// src/models/qwen4exp/kernels/kv_disk_prefetch.cu - compact INT8 index cache and Tensor Core disk prefetch kernels.
#include "basalt/models/qwen4exp/kernels/kv_disk_prefetch.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kIdxDim = 128;
constexpr int kIdxQHeads = 4;
constexpr int kPfThreads = 256;
constexpr int kPfWarps = kPfThreads / 32;
constexpr int kPfCollectGrid = 64;
// 256 monotone positive-float bins across [2^-6, 2^+10] (16 mantissa bins per power of 2 = 6.25% width):
// bin 0 = non-positive/non-finite, bin 1 = (0, 2^-6], bin 2..254 = [2^-6, 2^+10), bin 255 = >= 2^+10.
constexpr int kBinShift = 19;
constexpr int kBinBias = (0x3C800000 >> kBinShift) - 1;
constexpr int kSqStride = 36;   // 36 int32s (144 B = 9 x 16 B): 16B-aligned and (4*g + q4) % 32 is bank-conflict-free

void check_pf(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return;
    basalt::log::error("basalt", "kv_disk_prefetch: %s: %s", what, cudaGetErrorString(e));
    std::exit(1);
}

__device__ __forceinline__ int32_t pack_i8x4(float a, float b, float c, float d, float inv) {
    auto q = [inv](float x) -> uint32_t {
        const int v = isfinite(x) ? max(-127, min(127, __float2int_rn(x * inv))) : 0;
        return static_cast<uint32_t>(v) & 0xFFu;
    };
    return static_cast<int32_t>(q(a) | (q(b) << 8) | (q(c) << 16) | (q(d) << 24));
}

__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void mma16832_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Quantizes one 128-dim FP32 pooled key row into 128 B signed int8 + 1 FP16 scale using one warp.
__device__ __forceinline__ void quantize_block_warp(const float* __restrict__ idx_pooled, int64_t pooled_stride,
                                                    int8_t* __restrict__ codes, uint16_t* __restrict__ scales,
                                                    int64_t b, int lane) {
    const float4 v = reinterpret_cast<const float4*>(idx_pooled + b * pooled_stride)[lane];
    float am = 0.0f;
    if (isfinite(v.x)) am = fmaxf(am, fabsf(v.x));
    if (isfinite(v.y)) am = fmaxf(am, fabsf(v.y));
    if (isfinite(v.z)) am = fmaxf(am, fabsf(v.z));
    if (isfinite(v.w)) am = fmaxf(am, fabsf(v.w));
    am = warp_max_f(am);

    __half sh = __float2half_rn(0.0f);
    float inv = 0.0f;
    if (am > 0.0f) {
        sh = __float2half_rn(am / 127.0f);
        float sf = __half2float(sh);
        if (sf == 0.0f) {
            sh = __float2half_ru(am / 127.0f);
            sf = __half2float(sh);
        }
        if (sf > 0.0f) inv = 1.0f / sf;
    }
    reinterpret_cast<int32_t*>(codes)[b * 32 + lane] = pack_i8x4(v.x, v.y, v.z, v.w, inv);
    if (lane == 0) scales[b] = __half_as_ushort(sh);
}

__device__ __forceinline__ uint8_t pf_score_bin(float sc) {
    if (!(sc > 0.0f) || !isfinite(sc)) return 0u;
    const uint32_t bits = __float_as_uint(sc);
    const int raw = static_cast<int>(bits >> kBinShift) - kBinBias;
    return static_cast<uint8_t>(raw <= 0 ? 1 : (raw >= kKvDiskPfHistBins - 1 ? kKvDiskPfHistBins - 1 : raw));
}

// Quantizes an explicit block range [b0, b1) (called on prefill and once per 64-block decode flush).
__device__ void quantize_range_stage(const float* __restrict__ idx_pooled, int64_t pooled_stride,
                                     KvDiskPrefetchDev pf, int64_t b0, int64_t b1, int cta, int n_cta) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t stride = (int64_t) n_cta * kPfWarps;
    for (int64_t b = b0 + (int64_t) cta * kPfWarps + warp; b < b1; b += stride)
        quantize_block_warp(idx_pooled, pooled_stride, pf.idx_q8p_codes, pf.idx_q8p_scales, b, lane);
    if (cta == 0 && threadIdx.x == 0 && pf.idx_q8p_synced != nullptr)
        atomicMax(pf.idx_q8p_synced, static_cast<int32_t>(b1));
}

__global__ void __launch_bounds__(kPfThreads)
disk_idx_q8p_quantize_kernel(const float* __restrict__ idx_pooled, int64_t pooled_stride, KvDiskPrefetchDev pf,
                             int64_t b0, int64_t b1) {
    quantize_range_stage(idx_pooled, pooled_stride, pf, b0, b1, (int) blockIdx.x, (int) gridDim.x);
}

__global__ void disk_idx_q8p_rewind_kernel(int32_t* synced, int32_t limit) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && synced != nullptr) {
        const int32_t cur = *synced;
        *synced = limit <= 0 ? 0 : (cur < limit ? cur : limit);
    }
}

// Computes each row's 256-bin cutoff and resets the global histogram; executed inline by the last arriving scan CTA.
__device__ void thresh_stage_inline(const KvDiskPrefetchDev& pf, int lim, int n_q, int pf_k) {
    __shared__ uint32_t wsum[kPfWarps];
    __shared__ int s_cut;

    if (threadIdx.x == 0) {
        pf.pf_ctl[kKvDiskPfMaxRows + 0] = 0;   // pf_count
        pf.pf_ctl[kKvDiskPfMaxRows + 1] = 0;   // collect cta_arrived
        pf.pf_ctl[kKvDiskPfMaxRows + 2] = lim;
    }
    __syncthreads();
    if (lim <= 0) return;

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bin = (kKvDiskPfHistBins - 1) - tid;
    const uint32_t target = static_cast<uint32_t>(pf_k);

    for (int t = 0; t < n_q; ++t) {
        uint32_t* g_hist = pf.pf_hist + (int64_t) t * kKvDiskPfHistBins;
        const uint32_t c = bin > 0 ? g_hist[bin] : 0u;
        g_hist[bin] = 0u;

        uint32_t x = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        if (lane == 31) wsum[warp] = x;
        __syncthreads();
        if (warp == 0) {
            uint32_t wv = lane < kPfWarps ? wsum[lane] : 0u;
#pragma unroll
            for (int o = 1; o < kPfWarps; o <<= 1) {
                const uint32_t y = __shfl_up_sync(0xffffffffu, wv, o);
                if (lane >= o) wv += y;
            }
            if (lane < kPfWarps) wsum[lane] = wv;
        }
        if (tid == 0) s_cut = 1;
        __syncthreads();

        const uint32_t incl = x + (warp > 0 ? wsum[warp - 1] : 0u);
        const uint32_t excl = incl - c;
        if (bin > 0 && excl < target && incl >= target) {
            const uint32_t need = target - excl;
            // Avoid spilling a large tie bin when excl already covers >= 87.5% of target and needs <= 25% of bin.
            const bool bump = (bin < kKvDiskPfHistBins - 1) && (need <= (c >> 2)) && (excl * 8u >= target * 7u);
            s_cut = bump ? (bin + 1) : bin;
        }
        __syncthreads();
        if (tid == 0) pf.pf_ctl[t] = s_cut;
        __syncthreads();
    }
}

// Stage 1 (fused scan + threshold):
//   - NQ == 1: 8-lane-per-block coalesced int4 DP4A with register-resident queries (zero SMEM loads in scan loop).
//   - NQ >= 2: 4x coalesced int4 loads into bank-conflict-free SMEM staging tile -> INT8 Tensor Core m16n8k32 MMA.
// Both paths write coalesced 32-byte uint8_t score bins per 32-block warp chunk and run thresh_stage on the last CTA.
template <int NQ>
__device__ void score_hist_thresh_stage(const KvDiskPrefetchDev& pf, const float* __restrict__ q_idx,
                                        const int32_t* __restrict__ steps, int n_q, int pf_k,
                                        uint8_t* __restrict__ pf_scores, int cta, int n_cta) {
    constexpr int NT = (NQ + 1) / 2;
    constexpr bool kUseMma = (NQ >= 2);
    constexpr int kSaW = kUseMma ? kPfWarps : 1;
    constexpr int kSaR = kUseMma ? 16 : 1;
    constexpr int kSaC = kUseMma ? kSqStride : 1;

    alignas(16) __shared__ int32_t sq[NT * 8][kSqStride];
    alignas(16) __shared__ int32_t s_a[kSaW][kSaR][kSaC];
    __shared__ float sqs[NT * 8];
    __shared__ uint32_t s_hist[NQ][kKvDiskPfHistBins];
    __shared__ uint8_t s_buf[NQ][kPfWarps][32];
    __shared__ int s_lim, s_last;

    if (threadIdx.x == 0) {
        const int64_t fl = pf.flushed_blocks != nullptr ? *pf.flushed_blocks : 0;
        const int64_t sy = pf.idx_q8p_synced != nullptr ? static_cast<int64_t>(*pf.idx_q8p_synced) : fl;
        int64_t lim64 = fl < sy ? fl : sy;
        if (pf.max_blocks < lim64) lim64 = pf.max_blocks;
        int lim = static_cast<int>(lim64);
        const int nb0 = steps[kStepNBid];
        if (nb0 < lim) lim = nb0;
        s_lim = lim > 0 ? lim : 0;
    }
    __syncthreads();
    const int lim = s_lim;

    if (lim > 0) {
        for (int i = (int) threadIdx.x; i < NQ * kKvDiskPfHistBins; i += kPfThreads)
            (&s_hist[0][0])[i] = 0u;
        for (int i = (int) threadIdx.x; i < NT * 8 * kSqStride; i += kPfThreads)
            (&sq[0][0])[i] = 0;
        if ((int) threadIdx.x < NT * 8) sqs[threadIdx.x] = 0.0f;
        __syncthreads();

        const int lane = (int) (threadIdx.x & 31);
        const int warp = (int) (threadIdx.x >> 5);

        // Quantize all n_q * 4 query heads into padded SMEM (one warp per head).
        const int total_qh = n_q * kIdxQHeads;
        for (int qh = warp; qh < total_qh; qh += kPfWarps) {
            const float4 v = reinterpret_cast<const float4*>(q_idx + (int64_t) qh * kIdxDim)[lane];
            float am = 0.0f;
            if (isfinite(v.x)) am = fmaxf(am, fabsf(v.x));
            if (isfinite(v.y)) am = fmaxf(am, fabsf(v.y));
            if (isfinite(v.z)) am = fmaxf(am, fabsf(v.z));
            if (isfinite(v.w)) am = fmaxf(am, fabsf(v.w));
            am = warp_max_f(am);
            const float sc = am > 0.0f ? (am / 127.0f) : 0.0f;
            const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
            sq[qh][lane] = pack_i8x4(v.x, v.y, v.z, v.w, inv);
            if (lane == 0) sqs[qh] = sc;
        }
        __syncthreads();

        const int4* codes16 = reinterpret_cast<const int4*>(pf.idx_q8p_codes);
        const uint16_t* scales = pf.idx_q8p_scales;
        const int n_chunks = (lim + 31) >> 5;
        const int warp_global = cta * kPfWarps + warp;
        const int total_warps = n_cta * kPfWarps;
        const int sub = lane & 7;
        const int grp = lane >> 3;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if constexpr (kUseMma) {
            const int g = lane >> 2;
            const int q4 = lane & 3;

            [[maybe_unused]] uint32_t b_reg[4][2];
            if constexpr (NT == 1) {
#pragma unroll
                for (int kstep = 0; kstep < 4; ++kstep) {
                    const int wb = kstep * 8 + q4;
                    b_reg[kstep][0] = static_cast<uint32_t>(sq[g][wb]);
                    b_reg[kstep][1] = static_cast<uint32_t>(sq[g][wb + 4]);
                }
            }

            for (int ch = warp_global; ch < n_chunks; ch += total_warps) {
                const int b_chunk = ch << 5;
                const bool full_chunk = (b_chunk + 32 <= lim);
#pragma unroll
                for (int ts = 0; ts < 2; ++ts) {
                    const int b0 = b_chunk + (ts << 4);
                    // 4x coalesced 128-bit loads (512 B/inst) into conflict-free padded SMEM tile s_a[warp][16][36].
#pragma unroll 2
                    for (int r4 = 0; r4 < 4; ++r4) {
                        const int rr = (r4 << 2) + grp;
                        const int b = b0 + rr;
                        const int4 v16 = (full_chunk || b < lim) ? __ldg(codes16 + (int64_t) b * 8 + sub)
                                                                 : make_int4(0, 0, 0, 0);
                        *reinterpret_cast<int4*>(&s_a[warp][rr][sub * 4]) = v16;
                    }
                    __syncwarp();

                    const int r0 = b0 + g;
                    const int r1 = b0 + g + 8;
                    const bool v0 = full_chunk || (r0 < lim);
                    const bool v1 = full_chunk || (r1 < lim);
                    const float ks0 = v0 ? __half2float(__ushort_as_half(__ldg(scales + r0))) : 0.0f;
                    const float ks1 = v1 ? __half2float(__ushort_as_half(__ldg(scales + r1))) : 0.0f;

                    int acc[NT][4];
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0;

#pragma unroll
                    for (int kstep = 0; kstep < 4; ++kstep) {
                        const int wb = kstep * 8 + q4;
                        const uint32_t a0 = static_cast<uint32_t>(s_a[warp][g][wb]);
                        const uint32_t a2 = static_cast<uint32_t>(s_a[warp][g][wb + 4]);
                        const uint32_t a1 = static_cast<uint32_t>(s_a[warp][g + 8][wb]);
                        const uint32_t a3 = static_cast<uint32_t>(s_a[warp][g + 8][wb + 4]);
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            uint32_t bw0, bw1;
                            if constexpr (NT == 1) {
                                bw0 = b_reg[kstep][0];
                                bw1 = b_reg[kstep][1];
                            } else {
                                bw0 = static_cast<uint32_t>(sq[nt * 8 + g][wb]);
                                bw1 = static_cast<uint32_t>(sq[nt * 8 + g][wb + 4]);
                            }
                            mma16832_s8(acc[nt], a0, a1, a2, a3, bw0, bw1);
                        }
                    }

#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int tq = nt * 2 + (q4 >> 1);
                        const float qsc0 = sqs[nt * 8 + 2 * q4 + 0];
                        const float qsc1 = sqs[nt * 8 + 2 * q4 + 1];
                        float p0 = fmaxf(0.0f, static_cast<float>(acc[nt][0]) * qsc0 * ks0) +
                                   fmaxf(0.0f, static_cast<float>(acc[nt][1]) * qsc1 * ks0);
                        float p1 = fmaxf(0.0f, static_cast<float>(acc[nt][2]) * qsc0 * ks1) +
                                   fmaxf(0.0f, static_cast<float>(acc[nt][3]) * qsc1 * ks1);
                        p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
                        p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
                        if ((q4 & 1) == 0 && tq < n_q) {
                            if (v0) {
                                const uint8_t bn0 = pf_score_bin(p0);
                                s_buf[tq][warp][(ts << 4) + g] = bn0;
                                atomicAdd(&s_hist[tq][bn0], 1u);
                            }
                            if (v1) {
                                const uint8_t bn1 = pf_score_bin(p1);
                                s_buf[tq][warp][(ts << 4) + g + 8] = bn1;
                                atomicAdd(&s_hist[tq][bn1], 1u);
                            }
                        }
                    }
                    __syncwarp();
                }
                if (full_chunk || (b_chunk + lane < lim)) {
#pragma unroll
                    for (int t = 0; t < NQ; ++t) {
                        if (t >= n_q) break;
                        pf_scores[(int64_t) t * pf.max_blocks + b_chunk + lane] = s_buf[t][warp][lane];
                    }
                }
            }
        } else
#endif
        {
            // NQ == 1 (or < sm_90 fallback): 8-lane-per-block coalesced int4 DP4A with register-cached queries.
            int4 q0_r[kIdxQHeads];
            float qs0_r[kIdxQHeads];
            if constexpr (NQ == 1) {
#pragma unroll
                for (int h = 0; h < kIdxQHeads; ++h) {
                    q0_r[h] = *reinterpret_cast<const int4*>(&sq[h][sub * 4]);
                    qs0_r[h] = sqs[h];
                }
            }
            for (int ch = warp_global; ch < n_chunks; ch += total_warps) {
                const int b_chunk = ch << 5;
                const bool full_chunk = (b_chunk + 32 <= lim);
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int b = b_chunk + (u << 2) + grp;
                    const bool valid = full_chunk || (b < lim);
                    const int64_t b_safe = valid ? static_cast<int64_t>(b) : 0;
                    const int4 k16 = valid ? __ldg(codes16 + b_safe * 8 + sub) : make_int4(0, 0, 0, 0);
                    const float ks =
                        (valid && sub == 0) ? __half2float(__ushort_as_half(__ldg(scales + b_safe))) : 0.0f;
#pragma unroll
                    for (int t = 0; t < NQ; ++t) {
                        if (t >= n_q) break;
                        float sc = 0.0f;
#pragma unroll
                        for (int h = 0; h < kIdxQHeads; ++h) {
                            int4 q16;
                            if constexpr (NQ == 1) q16 = q0_r[h];
                            else q16 = *reinterpret_cast<const int4*>(&sq[t * kIdxQHeads + h][sub * 4]);
                            int32_t acc = __dp4a(k16.x, q16.x, 0);
                            acc = __dp4a(k16.y, q16.y, acc);
                            acc = __dp4a(k16.z, q16.z, acc);
                            acc = __dp4a(k16.w, q16.w, acc);
                            acc += __shfl_down_sync(0xffffffffu, acc, 4);
                            acc += __shfl_down_sync(0xffffffffu, acc, 2);
                            acc += __shfl_down_sync(0xffffffffu, acc, 1);
                            if (valid && sub == 0) {
                                float qsc;
                                if constexpr (NQ == 1) qsc = qs0_r[h];
                                else qsc = sqs[t * kIdxQHeads + h];
                                const float d = static_cast<float>(acc) * qsc * ks;
                                if (d > 0.0f) sc += d;
                            }
                        }
                        if (valid && sub == 0) {
                            const uint8_t bn = pf_score_bin(sc);
                            s_buf[t][warp][(u << 2) + grp] = bn;
                            atomicAdd(&s_hist[t][bn], 1u);
                        }
                    }
                }
                __syncwarp();
                if (full_chunk || (b_chunk + lane < lim)) {
#pragma unroll
                    for (int t = 0; t < NQ; ++t) {
                        if (t >= n_q) break;
                        pf_scores[(int64_t) t * pf.max_blocks + b_chunk + lane] = s_buf[t][warp][lane];
                    }
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < NQ; ++t) {
            if (t >= n_q) break;
            uint32_t* g_hist = pf.pf_hist + (int64_t) t * kKvDiskPfHistBins;
            const uint32_t c = s_hist[t][threadIdx.x];
            if (c != 0u) atomicAdd(g_hist + threadIdx.x, c);
        }
    }

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) s_last = (atomicAdd(&pf.pf_ctl[kKvDiskPfMaxRows + 3], 1) == n_cta - 1) ? 1 : 0;
    __syncthreads();
    if (!s_last) return;

    __threadfence();
    if (threadIdx.x == 0) pf.pf_ctl[kKvDiskPfMaxRows + 3] = 0;
    thresh_stage_inline(pf, lim, n_q, pf_k);
}

template <int NQ>
__global__ void __launch_bounds__(kPfThreads)
disk_pf_score_hist_thresh_kernel(KvDiskPrefetchDev pf, const float* __restrict__ q_idx,
                                 const int32_t* __restrict__ steps, int n_q, int pf_k,
                                 uint8_t* __restrict__ pf_scores) {
    score_hist_thresh_stage<NQ>(pf, q_idx, steps, n_q, pf_k, pf_scores, (int) blockIdx.x, (int) gridDim.x);
}

// Stage 2: collects predicted missing blocks (page_table[b] == -1) above any row's bin cutoff via warp-aggregated
// atomics and rings the prefetch doorbell without stalling the GPU.
__device__ void collect_stage(const KvDiskPrefetchDev& pf, const int32_t* __restrict__ page_table,
                              const uint8_t* __restrict__ pf_scores, int n_q, int max_emit, int cta, int n_cta) {
    __shared__ int s_lim;
    __shared__ uint8_t s_cut[kKvDiskPfMaxRows];
    __shared__ int s_last;

    if (threadIdx.x == 0) s_lim = pf.pf_ctl[kKvDiskPfMaxRows + 2];
    if ((int) threadIdx.x < n_q) s_cut[threadIdx.x] = static_cast<uint8_t>(pf.pf_ctl[threadIdx.x]);
    __syncthreads();

    const int lim = s_lim;
    if (lim <= 0) return;

    const int lane = (int) (threadIdx.x & 31);
    const int stride = n_cta * kPfThreads;
    for (int b_base = cta * kPfThreads; b_base < lim; b_base += stride) {
        const int b = b_base + (int) threadIdx.x;
        bool take = false;
        if (b < lim && __ldg(page_table + b) == -1) {
            for (int t = 0; t < n_q; ++t) {
                if (__ldg(pf_scores + (int64_t) t * pf.max_blocks + b) >= s_cut[t]) {
                    take = true;
                    break;
                }
            }
        }
        const unsigned mask = __ballot_sync(0xffffffffu, take);
        if (mask != 0u) {
            const int n_take = __popc(mask);
            int base = 0;
            if (lane == 0) base = atomicAdd(&pf.pf_ctl[kKvDiskPfMaxRows + 0], n_take);
            base = __shfl_sync(0xffffffffu, base, 0);
            if (take) {
                const int idx = base + __popc(mask & ((1u << lane) - 1u));
                if (idx < max_emit) pf.pf_blocks[idx] = b;
            }
        }
    }
    __threadfence();
    __syncthreads();

    if (threadIdx.x == 0) s_last = (atomicAdd(&pf.pf_ctl[kKvDiskPfMaxRows + 1], 1) == n_cta - 1) ? 1 : 0;
    __syncthreads();
    if (!s_last || threadIdx.x != 0) return;

    __threadfence();
    pf.pf_ctl[kKvDiskPfMaxRows + 1] = 0;
    int cnt = pf.pf_ctl[kKvDiskPfMaxRows + 0];
    if (cnt > max_emit) cnt = max_emit;
    if (cnt > 0 && pf.doorbell != nullptr && pf.doorbell->failed == 0) {
        const uint64_t seq = pf.doorbell->pf_gpu_seq + 1;
        pf.doorbell->pf_gpu_seq = seq;
        pf.doorbell->pf_layer = static_cast<uint32_t>(pf.layer);
        pf.doorbell->pf_count = static_cast<uint32_t>(cnt);
        __threadfence_system();
        pf.doorbell->pf_req_seq = seq;
        __threadfence_system();
    }
}

__global__ void __launch_bounds__(kPfThreads)
disk_pf_collect_kernel(KvDiskPrefetchDev pf, const int32_t* __restrict__ page_table,
                       const uint8_t* __restrict__ pf_scores, int n_q, int max_emit) {
    collect_stage(pf, page_table, pf_scores, n_q, max_emit, (int) blockIdx.x, (int) gridDim.x);
}

}  // namespace

void kv_disk_idx_q8p_quantize_range(const float* idx_pooled, int64_t pooled_stride, const KvDiskPrefetchDev& pf,
                                    int64_t b0, int64_t b1, void* stream) {
    if (idx_pooled == nullptr || pf.idx_q8p_codes == nullptr || pf.idx_dim != kIdxDim) return;
    if (b0 < 0) b0 = 0;
    if (b1 > pf.max_blocks) b1 = pf.max_blocks;
    if (b1 <= b0) return;
    const unsigned grid = static_cast<unsigned>(std::min<int64_t>(256, (b1 - b0 + kPfWarps - 1) / kPfWarps));
    disk_idx_q8p_quantize_kernel<<<grid, kPfThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        idx_pooled, pooled_stride, pf, b0, b1);
    check_pf("idx_q8p_quantize");
}

void kv_disk_idx_q8p_rewind(const KvDiskPrefetchDev& pf, int32_t limit, void* stream) {
    if (pf.idx_q8p_synced == nullptr) return;
    disk_idx_q8p_rewind_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(pf.idx_q8p_synced, limit);
    check_pf("idx_q8p_rewind");
}

void kv_disk_prefetch_select(const int32_t* page_table, const float* q_idx, const int32_t* steps, int64_t n_q,
                             const QsaShapes& s, const KvDiskPrefetchDev& pf, uint8_t* pf_scores, void* stream,
                             int pf_k) {
    if (page_table == nullptr || q_idx == nullptr || steps == nullptr || pf_scores == nullptr ||
        pf.doorbell == nullptr || pf.idx_q8p_codes == nullptr || pf.pf_blocks == nullptr ||
        pf.pf_hist == nullptr || pf.pf_ctl == nullptr || pf.pf_cap <= 0 || pf.layer < 0 ||
        n_q <= 0 || n_q > kKvDiskPfMaxRows || s.idx_dim != kIdxDim || s.idx_n_head != kIdxQHeads)
        return;

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int nq = static_cast<int>(n_q);
    const int topk = pf_k > 0 ? pf_k : kKvDiskPrefetchTopK;

    const unsigned scan_grid =
        static_cast<unsigned>(std::min<int64_t>(192, std::max<int64_t>(1, (pf.max_blocks + 255) / 256)));
    if (nq == 1)
        disk_pf_score_hist_thresh_kernel<1><<<scan_grid, kPfThreads, 0, cs>>>(pf, q_idx, steps, nq, topk, pf_scores);
    else if (nq <= 2)
        disk_pf_score_hist_thresh_kernel<2><<<scan_grid, kPfThreads, 0, cs>>>(pf, q_idx, steps, nq, topk, pf_scores);
    else if (nq <= 4)
        disk_pf_score_hist_thresh_kernel<4><<<scan_grid, kPfThreads, 0, cs>>>(pf, q_idx, steps, nq, topk, pf_scores);
    else
        disk_pf_score_hist_thresh_kernel<8><<<scan_grid, kPfThreads, 0, cs>>>(pf, q_idx, steps, nq, topk, pf_scores);
    check_pf("pf_score_hist_thresh");

    const int max_emit = static_cast<int>(std::min<int64_t>(pf.pf_cap, n_q * 512));
    disk_pf_collect_kernel<<<kPfCollectGrid, kPfThreads, 0, cs>>>(pf, page_table, pf_scores, nq, max_emit);
    check_pf("pf_collect");
}

}  // namespace basalt::kernels
