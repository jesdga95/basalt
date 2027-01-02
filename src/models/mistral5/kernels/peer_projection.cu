// src/models/mistral5/kernels/peer_projection.cu - Compute disjoint DeltaProduct and dense projection tiles on two cards.
#include "basalt/throw.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"
#include "models/mistral5/kernels/q8_1_put.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "kernels/cuda/mx_mma.cuh"
#include "kernels/cuda/native_mmvq_mx_epilogue.cuh"
#include "kernels/cuda/native_mmvq_mx_cpasync.cuh"
#include "basalt/kernels/native_mmvq.hpp"
namespace basalt::models::mistral5::asym {
namespace {
using namespace ::basalt::kernels;
template <int TY> __host__ __device__ constexpr int64_t row_bytes(int n_in) {
    return TY == 46 ? (int64_t)n_in / 128 * kMxBlock : (int64_t)n_in * 2;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Read-only weight load for MXFP8: wide blocks (16 or 32 warps, >= 4 superblocks per step) add a 256B L2 prefetch
// hint on the read-only path (without evict_first, so resident L2 data for adjacent kernels is not displaced); 8-warp
// blocks keep plain __ldg to avoid L2 over-fetching across high concurrent row counts.
template <int WPB> __device__ __forceinline__ uint32_t ld_mx_u32(const void* p) {
    if constexpr (WPB >= 16) {
        uint32_t v;
        asm volatile("ld.global.nc.L2::256B.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
        return v;
    } else {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
}
#endif

// Read-only loads can move before a grid dependency wait. Use coherent reads
// of the activations when an independent weight prefetch precedes the wait.
template <bool COHERENT, class T> __device__ __forceinline__ T mx_input(const T* p) {
    if constexpr (COHERENT)
        return *p;
    else
        return __ldg(p);
}

/// Stage: rows [row0, row0 + RPB) of `w_base` times columns [col0, col0 + 8 CT) of `x_base` (column c at
/// `x_base + c * x_col_words`), written to `y_base + (col0 + col) * y_col_stride + row0 + row`.
/// WPB is 8 (4 chains/warp), 16 (2 chains/warp), or 32 (1 chain/warp); RPB is 8 or 16 rows/block.
/// BF16_U4 uses 16-byte cache-streaming loads for BF16. GATHER: the block's rows are w_base's rows gather[row0 + i]
/// (written at row0 + i as before), each the bits it has in place.
/// STAGE = 1 (MXFP8, 16 rows, non-gather, non-paired): stages the first iteration's read-only weight loads before
/// pdl_wait() using plain __ldg, then consumes them after pdl_wait() before entering the main loop at m = 1.
/// PK: the activations are the packed records of native_mxfp8_pack_act, read as two 8-byte loads a column tile.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16, bool GATHER = false, bool COHERENT_X = false, int STAGE = 0,
          bool PAIRS = false, bool PK = false, bool VEC = false, bool FOUR = false, bool READER396 = false>
__device__ __forceinline__ void mx_mmvq_stage(const uint8_t* __restrict__ w_base, const uint32_t* x_base, float* __restrict__ y_base,
                                              int n_in, int ncols, int64_t x_col_words, int64_t y_col_stride, int row0, int col0,
                                              int tid, float* s_part, const int* __restrict__ gather = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WPB == 8 || WPB == 16 || WPB == 32);
    static_assert(RPB == 8 || RPB == 16);
    static_assert(STAGE == 0 || (STAGE == 1 && TY == 46 && RPB == 16 && !GATHER && !PAIRS));
    static_assert(!PK || (TY == 46 && !GATHER && !PAIRS && STAGE == 0));
#if __CUDA_ARCH__ >= 900
    constexpr int kStage = STAGE;
#else
    constexpr int kStage = 0;
#endif
    constexpr int kThreads = 32 * WPB;
    constexpr int kChains = 32 / WPB;
    constexpr int kQ = RPB == 16 ? 4 : 2;
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wp_lo = wp & 7, wp_hi = wp >> 3;
    const int nb = n_in / 32;
    const int64_t rb = row_bytes<TY>(n_in);
    const uint8_t* wra = w_base + (int64_t)(GATHER ? gather[row0 + g] : row0 + g) * rb;
    const uint8_t* wrb = GATHER ? w_base + (int64_t)gather[row0 + 8 + g] * rb : wra + 8 * rb;
    // the thread's activation columns: B fragment column 8 ct + g, C fragment columns 8 ct + 2 t and the next
    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g, c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = cg < ncols ? x_base + (int64_t)cg * x_col_words : nullptr;
        x0[ct] = c0 < ncols ? x_base + (int64_t)c0 * x_col_words : nullptr;
        x1[ct] = c0 + 1 < ncols ? x_base + (int64_t)(c0 + 1) * x_col_words : nullptr;
    }
    struct StagedMx {
        uint32_t wa0, wa1, sa;
        uint32_t wb0, wb1, sb;
    };
    [[maybe_unused]] StagedMx st[kStage > 0 ? kStage : 1] = {};
    if constexpr (kStage > 0) {
#pragma unroll
        for (int k = 0; k < kStage; ++k) {
            const int u = wp + WPB * k;
            if (u < nb) {
                const uint8_t* ba = wra + (int64_t)(u >> 2) * kMxBlock;
                const uint8_t* qa = ba + 4 + 32 * (u & 3) + 4 * t;
                st[k].wa0 = __ldg(reinterpret_cast<const uint32_t*>(qa));
                st[k].wa1 = __ldg(reinterpret_cast<const uint32_t*>(qa + 16));
                st[k].sa = __ldg(ba + (u & 3));
                const uint8_t* bb = wrb + (int64_t)(u >> 2) * kMxBlock;
                const uint8_t* qb = bb + 4 + 32 * (u & 3) + 4 * t;
                st[k].wb0 = __ldg(reinterpret_cast<const uint32_t*>(qb));
                st[k].wb1 = __ldg(reinterpret_cast<const uint32_t*>(qb + 16));
                st[k].sb = __ldg(bb + (u & 3));
            }
        }
        // Pin staged weight loads before pdl_wait() so they are not sunk past ACQBULK.
#pragma unroll
        for (int k = 0; k < kStage; ++k)
            asm volatile(""
                         : "+r"(st[k].wa0), "+r"(st[k].wa1), "+r"(st[k].sa), "+r"(st[k].wb0), "+r"(st[k].wb1),
                           "+r"(st[k].sb)::"memory");
        pdl_wait();
    }
    float acc[CT][kChains][kQ] = {};
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int src0 = (g << 2) | (t >> 1), src1 = src0 | 2;
    if constexpr (kStage > 0) {
#pragma unroll
        for (int m = 0; m < kStage; ++m) {
            const int u = wp + WPB * m;
            if (u >= nb) break;
            const int s = kChains == 1 ? 0 : (m & (kChains - 1));
            uint32_t a0[4], a1[4];
            a0[0] = mxmma::e4m3x2_half2(st[m].wa0);
            a0[2] = mxmma::e4m3x2_half2(st[m].wa0 >> 16);
            a1[0] = mxmma::e4m3x2_half2(st[m].wa1);
            a1[2] = mxmma::e4m3x2_half2(st[m].wa1 >> 16);
            a0[1] = mxmma::e4m3x2_half2(st[m].wb0);
            a0[3] = mxmma::e4m3x2_half2(st[m].wb0 >> 16);
            a1[1] = mxmma::e4m3x2_half2(st[m].wb1);
            a1[3] = mxmma::e4m3x2_half2(st[m].wb1 >> 16);
            const float dwa = mxmma::ue8m0_f32(st[m].sa), dwb = mxmma::ue8m0_f32(st[m].sb);
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                if (ct > 0 && col0 + 8 * ct >= ncols) break;
                const uint32_t q0 = xg[ct] ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 1 + t) : 0u;
                const uint32_t q1 = xg[ct] ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 5 + t) : 0u;
                const float d0 =
                    x0[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u))))
                           : 0.0f;
                const float d1 =
                    x1[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u))))
                           : 0.0f;
                float c[4];
                uint32_t b00, b01, b10, b11;
                mxmma::s8x4_half2(q0, b00, b01);
                mxmma::s8x4_half2(q1, b10, b11);
                mxmma::mma_f16_k16(c, a0, b00, b01, kZero);
                mxmma::mma_f16_k16(c, a1, b10, b11, c);
                acc[ct][s][0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc[ct][s][0]);
                acc[ct][s][1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc[ct][s][1]);
                acc[ct][s][2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc[ct][s][2]);
                acc[ct][s][3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc[ct][s][3]);
            }
        }
    }
    constexpr int stripe_unroll = FOUR && WPB == 16 && !VEC && !READER396 ? 6 : 4;
#pragma unroll stripe_unroll
    for (int m = kStage; m < (nb + WPB - 1) / WPB; ++m) {
        const int u = wp + WPB * m;
        if (u >= nb) break; // warp-uniform: the warps past the row's last block
        const int s = kChains == 1 ? 0 : (m & (kChains - 1));
        uint32_t a0[4], a1[4];
        float dwa = 1.0f, dwb = 1.0f;
        if constexpr (VEC) {
            static_assert(TY == 46 && RPB == 16 && !GATHER && !PAIRS && !PK && STAGE == 0);
            const uint8_t* tile = w_base + (size_t)row0 * rb;
            const auto* ptr = tile + 512 * u + 16 * lane;
            const uint32_t scales = __ldg(reinterpret_cast<const uint16_t*>(tile + 512 * nb) + u * 8 + g);
            uint4 v;
            asm volatile("ld.global.nc.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
            dwa = mxmma::ue8m0_f32(scales & 255u);
            dwb = mxmma::ue8m0_f32(scales >> 8);
            a0[0] = mxmma::e4m3x2_half2(v.x);
            a0[2] = mxmma::e4m3x2_half2(v.x >> 16);
            a1[0] = mxmma::e4m3x2_half2(v.y);
            a1[2] = mxmma::e4m3x2_half2(v.y >> 16);
            a0[1] = mxmma::e4m3x2_half2(v.z);
            a0[3] = mxmma::e4m3x2_half2(v.z >> 16);
            a1[1] = mxmma::e4m3x2_half2(v.w);
            a1[3] = mxmma::e4m3x2_half2(v.w >> 16);
        } else if constexpr (PAIRS) {
            static_assert(TY == 46 && RPB == 16 && !GATHER);
            const uint8_t* tile = w_base + (size_t)row0 * rb;
            const uint32_t* p = reinterpret_cast<const uint32_t*>(tile + (size_t)u * 512) + t * 8 + g;
            const uint32_t scales = __ldg(reinterpret_cast<const uint16_t*>(tile + (size_t)512 * nb) + u * 8 + g);
            dwa = mxmma::ue8m0_f32(scales & 255u);
            dwb = mxmma::ue8m0_f32(scales >> 8);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t q0 = __ldg(p + j * 32), q1 = __ldg(p + j * 32 + 64);
                a0[2 * j] = mxmma::e4m3x2_half2(q0);
                a0[2 * j + 1] = mxmma::e4m3x2_half2(q0 >> 16);
                a1[2 * j] = mxmma::e4m3x2_half2(q1);
                a1[2 * j + 1] = mxmma::e4m3x2_half2(q1 >> 16);
            }
        } else if constexpr (TY == 46) {
            const uint8_t* ba = wra + (u >> 2) * kMxBlock;
            const uint8_t* qa = ba + 4 + 32 * (u & 3) + 4 * t;
            const uint32_t wa0 = ld_mx_u32<WPB>(qa);
            const uint32_t wa1 = ld_mx_u32<WPB>(qa + 16);
            a0[0] = mxmma::e4m3x2_half2(wa0);
            a0[2] = mxmma::e4m3x2_half2(wa0 >> 16);
            a1[0] = mxmma::e4m3x2_half2(wa1);
            a1[2] = mxmma::e4m3x2_half2(wa1 >> 16);
            // Keep the 4-byte UE8M0 header on read-only L1 (__ldg): 4 warps share each superblock's header.
            dwa = mxmma::ue8m0_f32(__ldg(ba + (u & 3)));
            if constexpr (RPB == 16) {
                const uint8_t* bb = wrb + (u >> 2) * kMxBlock;
                const uint8_t* qb = bb + 4 + 32 * (u & 3) + 4 * t;
                const uint32_t wb0 = ld_mx_u32<WPB>(qb);
                const uint32_t wb1 = ld_mx_u32<WPB>(qb + 16);
                a0[1] = mxmma::e4m3x2_half2(wb0);
                a0[3] = mxmma::e4m3x2_half2(wb0 >> 16);
                a1[1] = mxmma::e4m3x2_half2(wb1);
                a1[3] = mxmma::e4m3x2_half2(wb1 >> 16);
                dwb = mxmma::ue8m0_f32(__ldg(bb + (u & 3)));
            } else {
                a0[1] = 0u;
                a0[3] = 0u;
                a1[1] = 0u;
                a1[3] = 0u;
            }
        } else if constexpr (BF16_U4) { // four lanes read 64 contiguous bytes via 16-byte streaming loads, then shuffle
            const uint4 qa = ld_cs_u4(wra + 64 * u + 16 * t);
            const uint32_t a0_lo_x = __shfl_sync(0xffffffffu, qa.x, src0);
            const uint32_t a0_lo_y = __shfl_sync(0xffffffffu, qa.y, src0);
            const uint32_t a0_hi_x = __shfl_sync(0xffffffffu, qa.z, src0);
            const uint32_t a0_hi_y = __shfl_sync(0xffffffffu, qa.w, src0);
            const uint32_t a1_lo_x = __shfl_sync(0xffffffffu, qa.x, src1);
            const uint32_t a1_lo_y = __shfl_sync(0xffffffffu, qa.y, src1);
            const uint32_t a1_hi_x = __shfl_sync(0xffffffffu, qa.z, src1);
            const uint32_t a1_hi_y = __shfl_sync(0xffffffffu, qa.w, src1);
            a0[0] = (t & 1) ? a0_hi_x : a0_lo_x;
            a0[2] = (t & 1) ? a0_hi_y : a0_lo_y;
            a1[0] = (t & 1) ? a1_hi_x : a1_lo_x;
            a1[2] = (t & 1) ? a1_hi_y : a1_lo_y;
            if constexpr (RPB == 16) {
                const uint4 qb = ld_cs_u4(wrb + 64 * u + 16 * t);
                const uint32_t b0_lo_x = __shfl_sync(0xffffffffu, qb.x, src0);
                const uint32_t b0_lo_y = __shfl_sync(0xffffffffu, qb.y, src0);
                const uint32_t b0_hi_x = __shfl_sync(0xffffffffu, qb.z, src0);
                const uint32_t b0_hi_y = __shfl_sync(0xffffffffu, qb.w, src0);
                const uint32_t b1_lo_x = __shfl_sync(0xffffffffu, qb.x, src1);
                const uint32_t b1_lo_y = __shfl_sync(0xffffffffu, qb.y, src1);
                const uint32_t b1_hi_x = __shfl_sync(0xffffffffu, qb.z, src1);
                const uint32_t b1_hi_y = __shfl_sync(0xffffffffu, qb.w, src1);
                a0[1] = (t & 1) ? b0_hi_x : b0_lo_x;
                a0[3] = (t & 1) ? b0_hi_y : b0_lo_y;
                a1[1] = (t & 1) ? b1_hi_x : b1_lo_x;
                a1[3] = (t & 1) ? b1_hi_y : b1_lo_y;
            } else {
                a0[1] = 0u;
                a0[3] = 0u;
                a1[1] = 0u;
                a1[3] = 0u;
            }
        } else { // values 4 t .. 4 t + 3 and 16 + 4 t .. as bf16 pairs
            const uint2 va0 = __ldg(reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 4 * t)));
            const uint2 va1 = __ldg(reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 16 + 4 * t)));
            a0[0] = va0.x;
            a0[2] = va0.y;
            a1[0] = va1.x;
            a1[2] = va1.y;
            if constexpr (RPB == 16) {
                const uint2 vb0 = __ldg(reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 4 * t)));
                const uint2 vb1 = __ldg(reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 16 + 4 * t)));
                a0[1] = vb0.x;
                a0[3] = vb0.y;
                a1[1] = vb1.x;
                a1[3] = vb1.y;
            } else {
                a0[1] = 0u;
                a0[3] = 0u;
                a1[1] = 0u;
                a1[3] = 0u;
            }
        }
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break; // block-uniform: the column tiles past the call's columns
            uint32_t q0, q1;
            float d0, d1;
            if constexpr (PK) { // the packed activations: one 8-byte load of the lane's two q words, one of its two scales
                const uint32_t* rec = x_base + ((int64_t)u * ((ncols + 7) >> 3) + (col0 >> 3) + ct) * 72;
                const uint2 qq = mx_input<COHERENT_X>(reinterpret_cast<const uint2*>(rec + (g * 4 + t) * 2));
                const float2 dd = mx_input<COHERENT_X>(reinterpret_cast<const float2*>(rec + 64 + 2 * t));
                q0 = qq.x;
                q1 = qq.y;
                d0 = dd.x;
                d1 = dd.y;
            } else if constexpr (READER396) {
                static_assert(TY == 46 && CT == 1 && WPB == 16 && RPB == 16 && FOUR && COHERENT_X && !GATHER && !PAIRS && !VEC &&
                              !PK && STAGE == 0);
                // One warp reads up to three raw Q8_1 records. Lanes 12..15 and 28..31
                // supply header words. Zero-fill missing columns before all three shuffles.
                const int side = lane >> 4;
                const int group = g & 3;
                const bool header = group == 3;
                const int xcol = header ? (2 * t + side) : group;
                const int word = header ? 0 : (1 + t + 4 * side);
                const uint32_t v = xcol < ncols ? mx_input<COHERENT_X>(x_base + xcol * x_col_words + 9 * u + word) : 0u;
                const uint32_t mate = __shfl_xor_sync(0xffffffffu, v, 16);
                const uint32_t even = __shfl_sync(0xffffffffu, v, 12 + t);
                const uint32_t odd = __shfl_sync(0xffffffffu, v, 28 + t);
                q0 = lane < 12 ? v : 0u;
                q1 = lane < 12 ? mate : 0u;
                d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(even)));
                d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(odd)));
            } else {
                q0 = xg[ct] ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 1 + t) : 0u;
                q1 = xg[ct] ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 5 + t) : 0u;
                d0 = x0[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u))))
                            : 0.0f;
                d1 = x1[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u))))
                            : 0.0f;
            }
            float c[4];
            if constexpr (TY == 46) {
                uint32_t b00, b01, b10, b11;
                mxmma::s8x4_half2(q0, b00, b01);
                mxmma::s8x4_half2(q1, b10, b11);
                mxmma::mma_f16_k16(c, a0, b00, b01, kZero);
                mxmma::mma_f16_k16(c, a1, b10, b11, c);
                acc[ct][s][0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc[ct][s][0]);
                acc[ct][s][1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc[ct][s][1]);
                if constexpr (RPB == 16) {
                    acc[ct][s][2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc[ct][s][2]);
                    acc[ct][s][3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc[ct][s][3]);
                }
            } else {
                mxmma::mma_bf16_k16(c, a0, mxmma::s8x2_bf16x2(q0), mxmma::s8x2_bf16x2(q0 >> 16), kZero);
                mxmma::mma_bf16_k16(c, a1, mxmma::s8x2_bf16x2(q1), mxmma::s8x2_bf16x2(q1 >> 16), c);
                acc[ct][s][0] = __fmaf_rn(d0, c[0], acc[ct][s][0]);
                acc[ct][s][1] = __fmaf_rn(d1, c[1], acc[ct][s][1]);
                if constexpr (RPB == 16) {
                    acc[ct][s][2] = __fmaf_rn(d0, c[2], acc[ct][s][2]);
                    acc[ct][s][3] = __fmaf_rn(d1, c[3], acc[ct][s][3]);
                }
            }
        }
    }
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        if (ct > 0 && col0 + 8 * ct >= ncols) break; // block-uniform
        if (ct > 0) __syncthreads();
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            const int col = 2 * t + (q & 1), row = 8 * (q >> 1) + g;
            float val;
            if constexpr (WPB == 8) {
                const float u0 = __fadd_rn(acc[ct][0][q], acc[ct][2][q]);
                const float u1 = __fadd_rn(acc[ct][1][q], acc[ct][3][q]);
                val = __fadd_rn(u0, u1);
            } else if constexpr (WPB == 16) {
                val = __fadd_rn(acc[ct][0][q], acc[ct][1][q]);
            } else {
                val = acc[ct][0][q];
            }
            if constexpr (FOUR) {
                static_assert(CT == 1 && RPB == 16 && (WPB == 8 || WPB == 16));
                // Inactive MMA columns still participate in the instruction.
                // Keep only columns 0..3. For each warp 64 consecutive results.
                if (col < 4) s_part[wp * 64 + col * 16 + row] = val;
            } else
                s_part[(col * RPB + row) * (WPB + 1) + wp_hi * 8 + wp_lo] = val;
        }
        __syncthreads();
        for (int idx = tid; idx < 8 * RPB; idx += kThreads) {
            const int row = idx & (RPB - 1), col = idx / RPB;
            if (col0 + 8 * ct + col >= ncols) continue;
            const float* p = s_part + (FOUR ? idx : (col * RPB + row) * (WPB + 1));
            float wv[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if constexpr (FOUR) {
                    if constexpr (WPB == 8)
                        wv[w] = p[64 * w];
                    else
                        wv[w] = __fadd_rn(p[64 * w], p[64 * (w + 8)]);
                } else if constexpr (WPB == 8) {
                    wv[w] = p[w];
                } else if constexpr (WPB == 16) {
                    wv[w] = __fadd_rn(p[w], p[8 + w]);
                } else {
                    const float u0 = __fadd_rn(p[w], p[16 + w]);
                    const float u1 = __fadd_rn(p[8 + w], p[24 + w]);
                    wv[w] = __fadd_rn(u0, u1);
                }
            }
            const float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
            const float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
            y_base[(int64_t)(col0 + 8 * ct + col) * y_col_stride + row0 + row] = __fadd_rn(r0, r1);
        }
    }
#else
    (void)w_base;
    (void)x_base;
    (void)y_base;
    (void)n_in;
    (void)ncols;
    (void)x_col_words;
    (void)y_col_stride;
    (void)row0;
    (void)col0;
    (void)tid;
    (void)s_part;
    (void)gather;
    __trap();
#endif
}

template <int CT, int WPB, int STAGE>
__global__ void __launch_bounds__(64 * WPB)
    branch_up(const uint8_t* __restrict__ W, const uint32_t* X, uint8_t* q_out, int n_in, int n_out, int ncols, float cap) {
    constexpr int kG = 32 * WPB, kR = 32;
    __shared__ float s_part[2][8 * 16 * (WPB + 1)];
    __shared__ __align__(16) float s_y[kMxEpiMaxCols * kR];
    pdl_launch_dependents();
    if constexpr (STAGE == 0) pdl_wait();
    const int tid = (int)threadIdx.x, h = tid / kG;
    const int row0 = int(blockIdx.x + blockIdx.x / 3) * kR;
    mx_mmvq_stage<46, CT, WPB, false, 16, false, true, STAGE>(W + (int64_t)(row0 + 16 * h) * row_bytes<46>(n_in), X, s_y + 16 * h,
                                                              n_in, ncols, (int64_t)(n_in / 32) * 9, kR, 0, 0, tid - h * kG,
                                                              s_part[h]);
    __syncthreads();
    const int c = tid >> 5, lane = tid & 31;
    if (c < ncols) mx_epi::relu2_q8_1_warp(s_y[c * 32 + lane], cap, q_out + ((int64_t)c * (n_out / 32) + blockIdx.x) * 36, lane);
}

__device__ __forceinline__ unsigned conditional_word(const unsigned* p, unsigned mask) {
    unsigned value = 0;
    asm("{ .reg .pred active; setp.ne.b32 active,%1,0; @active ld.global.cg.b32 %0,[%2]; }" : "+r"(value) : "r"(mask), "l"(p));
    return value;
}

__device__ __forceinline__ unsigned all_columns(unsigned word) {
    word |= __shfl_xor_sync(0xffffffffu, word, 4);
    return word | __shfl_xor_sync(0xffffffffu, word, 8);
}

// Sparse paired MXFP8 GEMV for 1..4 columns (K a multiple of 512, M = 3072): skips every weight pair whose
// Q8_1 activation bytes are zero across all live columns while preserving exact dense accumulation order.
template <bool Remote>
__global__ void __launch_bounds__(Remote ? 128 : 384, 2)
    branch_down(const unsigned char* __restrict__ w, const unsigned* __restrict__ x, float* __restrict__ y, float* __restrict__ other,
                int t_count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float partial[16 * 128];
    pdl_launch_dependents();
    pdl_wait();
    constexpr int nb = Remote ? 96 : 384;
    constexpr int stride = Remote ? 4 : 12;
    constexpr int M = 3072;
    const int r = blockIdx.x;
    const int tid = threadIdx.x, wp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    const int c = g % 4 < t_count ? g % 4 : 0;
    constexpr int codes = stride * 24;
    const unsigned* xg = x + 9 * codes * c;
    const unsigned* x0 = x + 9 * codes * (t * 2 < t_count ? t * 2 : 0);
    const unsigned* x1 = x + 9 * codes * (t * 2 + 1 < t_count ? t * 2 + 1 : 0);
    // Keep the 16-output tile of the ordinary paired kernel on both devices.
    const auto* base = w + (size_t)r * nb * 528;
    const auto* tile = reinterpret_cast<const unsigned*>(base) + 8 * t + g;
    const auto* sc = reinterpret_cast<const unsigned short*>(base + (size_t)nb * 512) + g;
    constexpr float zero[4] = {};
    float acc[2][4] = {};
#pragma unroll 2
    for (int i = 0; i < 24; ++i) {
        const int ix = wp + stride * i;
        const int u = Remote ? ix : wp + wp / 3 + 16 * i;
        const unsigned lo = __ldg(xg + ix * 9 + 1 + t), hi = __ldg(xg + ix * 9 + 5 + t);
        const unsigned ml = all_columns(lo), mh = all_columns(hi);
        const unsigned s = __ldg(sc + 8 * u);
        const unsigned* p = tile + 128 * u;
        const unsigned a = conditional_word(p, ml & 65535u);
        const unsigned b = conditional_word(p + 32, ml >> 16);
        const unsigned d = conditional_word(p + 64, mh & 65535u);
        const unsigned e = conditional_word(p + 96, mh >> 16);
        const float dx0 = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0 + ix * 9))));
        const float dx1 = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1 + ix * 9))));
        const float dw0 = mxmma::ue8m0_f32(s & 255u), dw1 = mxmma::ue8m0_f32(s >> 8);
        unsigned a0[4] = {mxmma::e4m3x2_half2(a), mxmma::e4m3x2_half2(a >> 16), mxmma::e4m3x2_half2(b), mxmma::e4m3x2_half2(b >> 16)};
        unsigned a1[4] = {mxmma::e4m3x2_half2(d), mxmma::e4m3x2_half2(d >> 16), mxmma::e4m3x2_half2(e), mxmma::e4m3x2_half2(e >> 16)};
        unsigned b00, b01, b10, b11;
        mxmma::s8x4_half2(lo, b00, b01);
        mxmma::s8x4_half2(hi, b10, b11);
        float dot[4];
        mxmma::mma_f16_k16(dot, a0, b00, b01, zero);
        mxmma::mma_f16_k16(dot, a1, b10, b11, dot);
        acc[i % 2][0] = __fmaf_rn(__fmul_rn(dx0, dw0), dot[0], acc[i % 2][0]);
        acc[i % 2][1] = __fmaf_rn(__fmul_rn(dx1, dw0), dot[1], acc[i % 2][1]);
        acc[i % 2][2] = __fmaf_rn(__fmul_rn(dx0, dw1), dot[2], acc[i % 2][2]);
        acc[i % 2][3] = __fmaf_rn(__fmul_rn(dx1, dw1), dot[3], acc[i % 2][3]);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int idx = (t * 2 + (q & 1)) * 16 + (q / 2) * 8 + g;
        partial[(Remote ? wp : (wp + wp / 3)) * 128 + (idx ^ ((idx >> 2) & 24))] = __fadd_rn(acc[0][q], acc[1][q]);
    }
    __syncthreads();
    if (tid < t_count * 16) {
        const float* p = partial + (tid ^ ((tid >> 2) & 24));
        const size_t dst = (size_t)(tid / 16) * M + 16 * r + tid % 16;
        if constexpr (Remote) {
            // Remote compact warp 0,1,2,3 represents original warp 3,7,11,15.
            const float z3 = __fadd_rn(p[0], p[256]);
            const float z7 = __fadd_rn(p[128], p[384]);
            y[dst] = __fadd_rn(z3, z7);
        } else {
            const float z0 = __fadd_rn(p[0], p[1024]), z1 = __fadd_rn(p[128], p[1152]);
            const float z2 = __fadd_rn(p[256], p[1280]), z4 = __fadd_rn(p[512], p[1536]);
            const float z5 = __fadd_rn(p[640], p[1664]), z6 = __fadd_rn(p[768], p[1792]);
            y[dst] = __fadd_rn(__fadd_rn(z0, z4), __fadd_rn(z2, z6));
            other[dst] = __fadd_rn(z1, z5);
        }
    }
#else
    (void)w;
    (void)x;
    (void)y;
    (void)t_count;
    __trap();
#endif
}

__global__ void branch_join(float* y, const float* odd, const float* remote) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = __fadd_rn(y[i], __fadd_rn(odd[i], remote[i]));
}
} // namespace
void branch_near(const uint8_t* up, const uint8_t* down, const void* x, void* h, float* y, float* other, int rows, float cap,
                 cudaStream_t st) {
    branch_up<1, 16, 1><<<288, 1024, 0, st>>>(up, (const uint32_t*)x, (uint8_t*)h, 3072, 9216, rows, cap);
    branch_down<false><<<192, 384, 0, st>>>(down, (const uint32_t*)h, y, other, rows);
    if (auto rc = cudaGetLastError(); rc != cudaSuccess) basalt::throw_runtime("peer projection near %s", cudaGetErrorString(rc));
}
void branch_far(const uint8_t* up, const uint8_t* down, const void* x, void* h, float* y, int rows, float cap, cudaStream_t st) {
    ::basalt::kernels::native_mxfp8_mmvq_relu2_q8_1(up, x, h, 3072, 3072, rows, cap, st);
    branch_down<true><<<192, 128, 0, st>>>(down, (const uint32_t*)h, y, nullptr, rows);
    if (auto rc = cudaGetLastError(); rc != cudaSuccess) basalt::throw_runtime("peer projection far %s", cudaGetErrorString(rc));
}
void branch_finish(float* y, const float* odd, const float* remote, int rows, cudaStream_t st) {
    branch_join<<<24 * rows, 128, 0, st>>>(y, odd, remote);
    if (cudaPeekAtLastError() != cudaSuccess) basalt::throw_runtime("peer projection finish");
}
} // namespace basalt::models::mistral5::asym
namespace basalt::models::mistral5::asym {
namespace fold {
// A grid on the helper stages the compact activation once, then reuses it across output tiles.
__global__ void __launch_bounds__(512, 3) four_main(const uint8_t* w, const uint32_t* x, float* y, int stride, int rows) {
    __shared__ float buf[16 * 64];
    mx_mmvq_stage<46, 1, 16, false, 16, false, true, 0, false, false, false, true>(w, x, y, 3072, rows, 864, stride, blockIdx.x * 16,
                                                                                   0, threadIdx.x, buf);
}
template <int W, bool V, bool FOUR = false, bool SPREAD = false>
__global__ void __launch_bounds__((32 * W), 2)
    helper_loop(const uint4* src, uint4* local, const uint8_t* w, float* out, int n, int rows) {
    auto g = cooperative_groups::this_grid();
    __shared__ float buf[FOUR ? 64 * W : 8 * 16 * (W + 1)];
    int tid = threadIdx.x;
    if constexpr (SPREAD) {
        // With <=4 rows there are <=27 512-byte chunks. Spread them among SMs before the grid fence.
        if (tid < 32)
            for (int i = blockIdx.x * 32 + tid; i < rows * 216; i += gridDim.x * 32)
                local[i] = src[i];
    } else {
        for (int i = blockIdx.x * (32 * W) + tid; i < rows * 216; i += gridDim.x * (32 * W))
            local[i] = src[i];
    }
    g.sync();
    for (int tile = blockIdx.x; tile < n / 16; tile += gridDim.x) {
        mx_mmvq_stage<46, 1, W, false, 16, false, true, 0, false, false, V, FOUR>(w, reinterpret_cast<const uint32_t*>(local), out,
                                                                                  3072, rows, 864, n, tile * 16, 0, tid, buf);
        __syncthreads();
    }
}
} // namespace fold
void four_grid(const void* w, const void* q, float* y, int n, int ld, int rows, cudaStream_t st) {
    fold::four_main<<<n / 16, 512, 0, st>>>(static_cast<const uint8_t*>(w), static_cast<const uint32_t*>(q), y, ld, rows);
    if (cudaPeekAtLastError() != cudaSuccess) basalt::throw_runtime("peer projection launch failed");
}
void helper_grid(const void* src, void* local, const uint8_t* w, void* dst, int n, int rows, cudaStream_t stream) {
    constexpr int threads = 256;
    auto fn = fold::helper_loop<8, true>;
    int dev, sm, k;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&k, fn, threads, 0) != cudaSuccess || k < 1)
        basalt::throw_runtime("peer projection grid unavailable");
    int blocks = sm * k;
    void* args[] = {&src, &local, &w, &dst, &n, &rows};
    auto rc = cudaLaunchCooperativeKernel((const void*)fn, dim3(blocks), dim3(threads), args, 0, stream);
    if (rc != cudaSuccess) basalt::throw_runtime("%s", cudaGetErrorString(rc));
}
} // namespace basalt::models::mistral5::asym

// Copies and prefetches run on the helper too. Keep them out of the cluster kernels.
namespace basalt::models::mistral5::asym {
namespace {
__global__ void fetch(const unsigned* p, int n) {
    // One word per sector. Do not retain a numerically modified copy.
    for (int i = 8 * (blockIdx.x * blockDim.x + threadIdx.x); i < n; i += 8 * gridDim.x * blockDim.x)
        asm volatile("{ .reg .u32 tmp; ld.global.cg.u32 tmp, [%0]; }" ::"l"(p + i) : "memory");
}
__global__ void move4(const uint4* in, uint4* out, int n, int ld) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < n) out[blockIdx.y * ld + col] = in[blockIdx.y * n + col];
}
} // namespace
void bring(const void* p, int bytes, int blocks, cudaStream_t st) {
    fetch<<<blocks, 128, 0, st>>>((const unsigned*)p, bytes / 4);
    if (cudaPeekAtLastError() != cudaSuccess) basalt::throw_runtime("peer projection prefetch launch");
}
void move_rows(const void* a, void* b, int bytes, int stride, int rows, cudaStream_t st) {
    if (bytes <= 0 || rows <= 0 || stride < bytes || ((uintptr_t(a) | uintptr_t(b) | bytes | stride) & 15))
        basalt::throw_runtime("peer projection invalid vector span");
    move4<<<dim3((bytes / 16 + 127) / 128, rows), 128, 0, st>>>((const uint4*)a, (uint4*)b, bytes / 16, stride / 16);
    if (cudaPeekAtLastError() != cudaSuccess) basalt::throw_runtime("peer projection move launch");
}
} // namespace basalt::models::mistral5::asym
