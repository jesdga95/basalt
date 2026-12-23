// src/kernels/cuda/native_mmvq_mx.cu - native_mmvq for MXFP8 (type 46) and BF16 (type 30) rows on tensor cores, against
// the Q8_1 activations of every other native_mmvq type (see include/basalt/kernels/native_mmvq.hpp).
//
// The arithmetic of nvfp4_grouped_mma.cuh's MXFP8 experts (mx_tile_mma): a block of 8 or 16 weight rows, its 8 logical
// warps taking the rows' 32-value blocks u = w + 8 j in turn; each block is two k16 MMAs from zero on exact operands
// (E4M3 codes and int8 values as f16, or BF16 weights and int8 values as bf16), then added as (d_x d_w) times that to
// one of four fp32 chains (j mod 4). Each logical warp's chains are added as (c0 + c2) + (c1 + c3), the warps as
// ((w0 + w4) + (w2 + w6)) + ((w1 + w5) + (w3 + w7)). A 16-warp block pairs (c0, c2) on warps 0..7 and (c1, c3) on
// warps 8..15; a 32-warp block splits all four chains across four physical warps per logical warp (wp = 8 c + w). All
// variants (mx_mmvq_stage, mx_mmvq_cpasync_stage, pair, grouped, rows) replay the exact same tree, so every output is
// bitwise identical across warp counts, row block sizes, load widths, and column counts.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/mxfp4_scale.hpp"
#include "basalt/kernels/pdl.hpp"
#include "mx_mma.cuh"
#include "native_mmvq_mx_cpasync.cuh"
#include "native_mmvq_mx_epilogue.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int kRowsPerBlock = 16;

template <int TY>
__host__ __device__ constexpr int64_t row_bytes(int n_in) {
    if constexpr (TY == 39) return (int64_t) n_in / 32 * 17;
    return TY == 46 ? (int64_t) n_in / 128 * kMxBlock : (int64_t) n_in * 2;
}

int stream_device(cudaStream_t stream) {
    int dev = -1;
#if CUDART_VERSION >= 12080
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        // cudaStreamGetDevice is disallowed on a capturing stream (even under Relaxed mode) and invalidates the
        // capture; fall through to cudaGetDevice while capturing.
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            if (cudaStreamGetDevice(stream, &dev) != cudaSuccess) {
                (void) cudaGetLastError();
                dev = -1;
            }
        } else if (ce != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
#else
    (void) stream;
#endif
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    return (dev >= 0 && dev < 64) ? dev : -1;
}

struct MxDeviceInfo {
    int sms = 0;
    bool integrated = false;
};

MxDeviceInfo device_info(cudaStream_t stream) {
    static std::atomic<int> known_sms[64];
    static std::atomic<int> known_integ[64];
    const int dev = stream_device(stream);
    if (dev < 0) return {};
    int sv = known_sms[dev].load(std::memory_order_acquire);
    if (sv == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            sv = sms;
        } else {
            (void) cudaGetLastError();
            sv = -1;
        }
        known_sms[dev].store(sv, std::memory_order_release);
    }
    int iv = known_integ[dev].load(std::memory_order_acquire);
    if (iv == 0) {
        int integ = 0;
        if (cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev) == cudaSuccess) {
            iv = integ != 0 ? 1 : -1;
        } else {
            (void) cudaGetLastError();
            iv = -1;
        }
        known_integ[dev].store(iv, std::memory_order_release);
    }
    return {sv > 0 ? sv : 0, iv > 0};
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Read-only weight load for MXFP8: wide blocks (16 or 32 warps, >= 4 superblocks per step) add a 256B L2 prefetch
// hint on the read-only path (without evict_first, so resident L2 data for adjacent kernels is not displaced); 8-warp
// blocks keep plain __ldg to avoid L2 over-fetching across high concurrent row counts.
template <int WPB>
__device__ __forceinline__ uint32_t ld_mx_u32(const void* p) {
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
template <bool COHERENT, class T>
__device__ __forceinline__ T mx_input(const T* p) {
    if constexpr (COHERENT) return *p;
    else return __ldg(p);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#include "native_mmvq_mxfp4.cuh"
#endif

/// Stage: rows [row0, row0 + RPB) of `w_base` times columns [col0, col0 + 8 CT) of `x_base` (column c at
/// `x_base + c * x_col_words`), written to `y_base + (col0 + col) * y_col_stride + row0 + row`.
/// WPB is 8 (4 chains/warp), 16 (2 chains/warp), or 32 (1 chain/warp); RPB is 8 or 16 rows/block.
/// BF16_U4 uses 16-byte cache-streaming loads for BF16. GATHER: the block's rows are w_base's rows gather[row0 + i]
/// (written at row0 + i as before), each the bits it has in place.
/// STAGE = 1 (MXFP8, 16 rows, non-gather, non-paired): stages the first iteration's read-only weight loads before
/// pdl_wait() using plain __ldg, then consumes them after pdl_wait() before entering the main loop at m = 1.
/// PK: the activations are the packed records of native_mxfp8_pack_act, read as two 8-byte loads a column tile.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16, bool GATHER = false, bool COHERENT_X = false,
          int STAGE = 0, bool PAIRS = false, bool PK = false>
__device__ __forceinline__ void mx_mmvq_stage(const uint8_t* __restrict__ w_base, const uint32_t* x_base,
                                              float* __restrict__ y_base, int n_in, int ncols, int64_t x_col_words,
                                              int64_t y_col_stride, int row0, int col0, int tid, float* s_part,
                                              const int* __restrict__ gather = nullptr) {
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
    const uint8_t* wra = w_base + (int64_t) (GATHER ? gather[row0 + g] : row0 + g) * rb;
    const uint8_t* wrb = GATHER ? w_base + (int64_t) gather[row0 + 8 + g] * rb : wra + 8 * rb;
    // the thread's activation columns: B fragment column 8 ct + g, C fragment columns 8 ct + 2 t and the next
    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g, c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = cg < ncols ? x_base + (int64_t) cg * x_col_words : nullptr;
        x0[ct] = c0 < ncols ? x_base + (int64_t) c0 * x_col_words : nullptr;
        x1[ct] = c0 + 1 < ncols ? x_base + (int64_t) (c0 + 1) * x_col_words : nullptr;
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
                const uint8_t* ba = wra + (int64_t) (u >> 2) * kMxBlock;
                const uint8_t* qa = ba + 4 + 32 * (u & 3) + 4 * t;
                st[k].wa0 = __ldg(reinterpret_cast<const uint32_t*>(qa));
                st[k].wa1 = __ldg(reinterpret_cast<const uint32_t*>(qa + 16));
                st[k].sa = __ldg(ba + (u & 3));
                const uint8_t* bb = wrb + (int64_t) (u >> 2) * kMxBlock;
                const uint8_t* qb = bb + 4 + 32 * (u & 3) + 4 * t;
                st[k].wb0 = __ldg(reinterpret_cast<const uint32_t*>(qb));
                st[k].wb1 = __ldg(reinterpret_cast<const uint32_t*>(qb + 16));
                st[k].sb = __ldg(bb + (u & 3));
            }
        }
        // Pin staged weight loads before pdl_wait() so they are not sunk past ACQBULK.
#pragma unroll
        for (int k = 0; k < kStage; ++k)
            asm volatile("" : "+r"(st[k].wa0), "+r"(st[k].wa1), "+r"(st[k].sa),
                              "+r"(st[k].wb0), "+r"(st[k].wb1), "+r"(st[k].sb) :: "memory");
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
                    x0[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
                const float d1 =
                    x1[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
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
    if constexpr (TY == 39) {
        static_assert(RPB == 16 && !GATHER && !PAIRS && !PK && STAGE == 0);
        mx4_tiles<CT, WPB, kChains>(wra, wrb, xg, x0, x1, wp, t, nb, col0, ncols, acc);
    } else {
#pragma unroll 4
    for (int m = kStage; m < (nb + WPB - 1) / WPB; ++m) {
        const int u = wp + WPB * m;
        if (u >= nb) break;   // warp-uniform: the warps past the row's last block
        const int s = kChains == 1 ? 0 : (m & (kChains - 1));
        uint32_t a0[4], a1[4];
        float dwa = 1.0f, dwb = 1.0f;
        if constexpr (PAIRS) {
            static_assert(TY == 46 && RPB == 16 && !GATHER);
            const uint8_t* tile = w_base + (size_t) row0 * rb;
            const uint32_t* p = reinterpret_cast<const uint32_t*>(tile + (size_t) u * 512) + t * 8 + g;
            const uint32_t scales = __ldg(reinterpret_cast<const uint16_t*>(tile + (size_t) 512 * nb) + u * 8 + g);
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
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        } else if constexpr (BF16_U4) {   // four lanes read 64 contiguous bytes via 16-byte streaming loads, then shuffle
            const uint4 qa = ld_cs_u4(wra + 64 * u + 16 * t);
            const uint32_t a0_lo_x = __shfl_sync(0xffffffffu, qa.x, src0);
            const uint32_t a0_lo_y = __shfl_sync(0xffffffffu, qa.y, src0);
            const uint32_t a0_hi_x = __shfl_sync(0xffffffffu, qa.z, src0);
            const uint32_t a0_hi_y = __shfl_sync(0xffffffffu, qa.w, src0);
            const uint32_t a1_lo_x = __shfl_sync(0xffffffffu, qa.x, src1);
            const uint32_t a1_lo_y = __shfl_sync(0xffffffffu, qa.y, src1);
            const uint32_t a1_hi_x = __shfl_sync(0xffffffffu, qa.z, src1);
            const uint32_t a1_hi_y = __shfl_sync(0xffffffffu, qa.w, src1);
            a0[0] = (t & 1) ? a0_hi_x : a0_lo_x; a0[2] = (t & 1) ? a0_hi_y : a0_lo_y;
            a1[0] = (t & 1) ? a1_hi_x : a1_lo_x; a1[2] = (t & 1) ? a1_hi_y : a1_lo_y;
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
                a0[1] = (t & 1) ? b0_hi_x : b0_lo_x; a0[3] = (t & 1) ? b0_hi_y : b0_lo_y;
                a1[1] = (t & 1) ? b1_hi_x : b1_lo_x; a1[3] = (t & 1) ? b1_hi_y : b1_lo_y;
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        } else {   // values 4 t .. 4 t + 3 and 16 + 4 t .. as bf16 pairs
            const uint2 va0 = __ldg(reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 4 * t)));
            const uint2 va1 = __ldg(reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 16 + 4 * t)));
            a0[0] = va0.x; a0[2] = va0.y;
            a1[0] = va1.x; a1[2] = va1.y;
            if constexpr (RPB == 16) {
                const uint2 vb0 = __ldg(reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 4 * t)));
                const uint2 vb1 = __ldg(reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 16 + 4 * t)));
                a0[1] = vb0.x; a0[3] = vb0.y;
                a1[1] = vb1.x; a1[3] = vb1.y;
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        }
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform: the column tiles past the call's columns
            uint32_t q0, q1;
            float d0, d1;
            if constexpr (PK) {   // the packed activations: one 8-byte load of the lane's two q words, one of its two scales
                const uint32_t* rec = x_base + ((int64_t) u * ((ncols + 7) >> 3) + (col0 >> 3) + ct) * 72;
                const uint2 qq = mx_input<COHERENT_X>(reinterpret_cast<const uint2*>(rec + (g * 4 + t) * 2));
                const float2 dd = mx_input<COHERENT_X>(reinterpret_cast<const float2*>(rec + 64 + 2 * t));
                q0 = qq.x; q1 = qq.y; d0 = dd.x; d1 = dd.y;
            } else {
                q0 = xg[ct] ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 1 + t) : 0u;
                q1 = xg[ct] ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 5 + t) : 0u;
                d0 = x0[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
                d1 = x1[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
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
    }
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform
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
            s_part[(col * RPB + row) * (WPB + 1) + wp_hi * 8 + wp_lo] = val;
        }
        __syncthreads();
        for (int idx = tid; idx < 8 * RPB; idx += kThreads) {
            const int row = idx & (RPB - 1), col = idx / RPB;
            if (col0 + 8 * ct + col >= ncols) continue;
            const float* p = s_part + (col * RPB + row) * (WPB + 1);
            float wv[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if constexpr (WPB == 8) {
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
            y_base[(int64_t) (col0 + 8 * ct + col) * y_col_stride + row0 + row] = __fadd_rn(r0, r1);
        }
    }
#else
    (void) w_base; (void) x_base; (void) y_base; (void) n_in; (void) ncols;
    (void) x_col_words; (void) y_col_stride; (void) row0; (void) col0; (void) tid; (void) s_part; (void) gather;
    __trap();
#endif
}

template <int CT, int WPB = 16, int STAGES = 3, int RPB = 16>
__global__ void __launch_bounds__(32 * WPB)
mx_mmvq_cpasync_kernel(const uint8_t* __restrict__ w_base, const uint32_t* __restrict__ x_base,
                       float* __restrict__ y_base, int n_in, int64_t ld_y, int ncols) {
    pdl_launch_dependents();
    pdl_wait();
    const int row0 = (int) blockIdx.x * RPB;
    mx_cpasync::mx_mmvq_cpasync_stage<CT, WPB, STAGES, RPB>(
        w_base, x_base, y_base + row0, n_in, ld_y, ncols, row0, (int) blockIdx.y * 8 * CT, (int) threadIdx.x);
}

// 32 rows per block as two sequential 16-row coalesced cp.async stages into shared memory, keeping static smem
// small enough for three blocks per SM while preserving mx_mmvq_relu2_q8_1_kernel's exact bits.
template <int CT, int WPB = 8, int STAGES = 3>
__global__ void __launch_bounds__(32 * WPB)
mx_mmvq_cpasync_relu2_q8_1_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X, uint8_t* q_out,
                                  int n_in, int n_out, int ncols, float cap) {
    constexpr int kR = 32;
    __shared__ __align__(16) float s_y[kMxEpiMaxCols * kR];
    pdl_launch_dependents();
    pdl_wait();
    const int tid = (int) threadIdx.x;
    const int row0 = (int) blockIdx.x * kR;
    for (int h = 0; h < 2; ++h) {
        if (h > 0) __syncthreads();
        mx_cpasync::mx_mmvq_cpasync_stage<CT, WPB, STAGES>(W, X, s_y + 16 * h, n_in, kR, ncols, row0 + 16 * h, 0, tid);
    }
    __syncthreads();
    const int lane = tid & 31;
    for (int c = tid >> 5; c < ncols; c += WPB)
        mx_epi::relu2_q8_1_warp(s_y[c * kR + lane], cap, q_out + ((int64_t) c * (n_out / 32) + blockIdx.x) * 36, lane);
}

/// Rows [RPB * blockIdx.x, + RPB) times columns [8 CT blockIdx.y, + 8 CT) of the Q8_1 activations X (column c's blocks at
/// X + 9 c (n_in / 32) words). TY 46: block_mxfp8 rows; TY 30: BF16 rows.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16, int Width = 0, bool PAIRS = false, bool PK = false>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_kernel(const uint8_t* __restrict__ W, const uint32_t* X,
                                                           float* __restrict__ Y, int n_in, int n_out, int ld_y,
                                                           int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    if constexpr (Width == 1536) {
        // Each warp prefetches one short weight row while the producer finishes the activations.
        static_assert(TY == 46 && WPB == RPB);
        constexpr int bytes = (Width / 128) * kMxBlock;
        const int row = (int) blockIdx.x * RPB + (threadIdx.x >> 5);
        const int off = (threadIdx.x & 31) * 128;
        if (off < bytes)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(W + (int64_t) row * bytes + off));
    }
    pdl_wait();
    if constexpr (Width) n_in = Width;
    (void) n_out;
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<TY, CT, WPB, BF16_U4, RPB, false, (TY == 39 || Width == 1536), 0, PAIRS, PK>(
        W, X, Y, n_in, ncols, x_col_words, (int64_t) ld_y, (int) blockIdx.x * RPB, (int) blockIdx.y * 8 * CT,
        (int) threadIdx.x, s_part);
}

/// 32 rows a block as two 16-row groups side by side (thread group h = threadIdx.x / (32 WPB) takes rows
/// [32 blockIdx.x + 16 h, + 16) with mx_mmvq_stage's WPB-warp tree, so every value has native_mxfp8_mmvq's bits), the
/// block's [ncols][32] outputs gathered in shared memory, then the clamped ReLU^2 into the q8_1 codes at q_out (column
/// c's block blockIdx.x at c * n_out / 32), a warp a column.
template <int CT, int WPB, int STAGE, int TY = 46>
__global__ void __launch_bounds__(64 * WPB) mx_mmvq_relu2_q8_1_kernel(const uint8_t* __restrict__ W,
                                                                      const uint32_t* X, uint8_t* q_out,
                                                                      int n_in, int n_out, int ncols, float cap) {
    constexpr int kG = 32 * WPB, kR = 32;
    __shared__ float s_part[2][8 * 16 * (WPB + 1)];
    __shared__ __align__(16) float s_y[kMxEpiMaxCols * kR];
    pdl_launch_dependents();
    if constexpr (STAGE == 0) pdl_wait();
    const int tid = (int) threadIdx.x, h = tid / kG;
    const int row0 = (int) blockIdx.x * kR;
    mx_mmvq_stage<TY, CT, WPB, false, 16, false, true, STAGE>(
        W + (int64_t) (row0 + 16 * h) * row_bytes<TY>(n_in), X, s_y + 16 * h, n_in, ncols,
        (int64_t) (n_in / 32) * 9, kR, 0, 0, tid - h * kG, s_part[h]);
    __syncthreads();
    const int c = tid >> 5, lane = tid & 31;
    if (c < ncols)
        mx_epi::relu2_q8_1_warp(s_y[c * 32 + lane], cap, q_out + ((int64_t) c * (n_out / 32) + blockIdx.x) * 36, lane);
}

/// Two equal-shape matrices sharing one Q8_1 input: blockIdx.y selects matrix 0 or 1, blockIdx.z the column tile.
template <int TY, int CT, int WPB, int RPB = 16>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_pair_kernel(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1, const uint32_t* __restrict__ X,
    float* __restrict__ Y0, float* __restrict__ Y1, int n_in, int n_out, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const uint8_t* W = blockIdx.y == 0 ? W0 : W1;
    float* Y = blockIdx.y == 0 ? Y0 : Y1;
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<TY, CT, WPB, false, RPB>(W, X, Y, n_in, ncols, x_col_words, (int64_t) n_out,
                                           (int) blockIdx.x * RPB, (int) blockIdx.z * 8 * CT, (int) threadIdx.x,
                                           s_part);
}

/// Block-diagonal grouped variant: group blockIdx.y, rows [RPB * blockIdx.x, + RPB), columns [8 CT blockIdx.z, + 8 CT).
template <int TY, int CT, int WPB = 8, int RPB = 16>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_grouped_kernel(const uint8_t* __restrict__ W,
                                                                   const uint32_t* __restrict__ X,
                                                                   float* __restrict__ Y, int n_in, int n_out,
                                                                   int n_groups, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const int grp = (int) blockIdx.y;
    const int64_t rb = row_bytes<TY>(n_in);
    const int64_t group_x_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<TY, CT, WPB, false, RPB>(W + (int64_t) grp * n_out * rb, X + (int64_t) grp * group_x_words,
                                           Y + (int64_t) grp * n_out, n_in, ncols, (int64_t) n_groups * group_x_words,
                                           (int64_t) n_groups * n_out, (int) blockIdx.x * RPB,
                                           (int) blockIdx.z * 8 * CT, (int) threadIdx.x, s_part);
}

/// Listed rows: column blockIdx.y's rows list[c * cap + i] for i < count[c] (16 a block), their logits into
/// y[c * cap + i]. The list is padded with valid rows to a multiple of 16.
__global__ void __launch_bounds__(512) mx_mmvq_rows_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                                           int n_in, const int* __restrict__ list,
                                                           const int* __restrict__ count, int cap, float* __restrict__ Y) {
    __shared__ float s_part[8 * 16 * (16 + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const int c = (int) blockIdx.y, row0 = (int) blockIdx.x * 16;
    if (row0 >= count[c]) return;   // block-uniform
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<46, 1, 16, false, 16, true>(W, X + (int64_t) c * x_col_words, Y + (int64_t) c * cap, n_in, 1,
                                              x_col_words, 0, row0, 0, (int) threadIdx.x, s_part, list + (int64_t) c * cap);
}

template <int TY>
void launch(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ld_y, int ncols, void* stream) {
    if (n_in <= 0 || n_in % ((TY == 46 || TY == 39) ? 128 : 32) != 0)
        throw std::invalid_argument((TY == 46 || TY == 39) ? "native MXFP8 / MXFP4 MMVQ requires n_in a positive multiple of 128"
                                                           : "native BF16 MMVQ requires n_in a positive multiple of 32");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 / BF16 MMVQ requires n_out a multiple of 16");
    if (ld_y < n_out) throw std::invalid_argument("native MXFP8 / BF16 MMVQ requires ld_y >= n_out");
    if (ncols <= 0) throw std::invalid_argument("native MMVQ requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & (TY == 39 ? 3 : 7)) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("native MXFP8 / BF16 MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const int row_blocks = n_out / kRowsPerBlock;
    const int y_tiles = (ncols + 8 * ct - 1) / (8 * ct);
    const int nb = n_in / 32;
    const dim3 grid((unsigned) row_blocks, (unsigned) y_tiles);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if constexpr (TY == 46) {
        const MxDeviceInfo dev = device_info(s);
        if (dev.integrated && (n_in % 512 == 0) && (reinterpret_cast<uintptr_t>(w) & 15) == 0) {
            if (ct == 1) {
                const dim3 grid8((unsigned) (n_out / 8), (unsigned) y_tiles);
                launch_pdl(mx_mmvq_cpasync_kernel<1, 16, 3, 8>, grid8, dim3(512), 0, s, w, x, y, n_in, (int64_t) ld_y,
                           ncols);
            } else if (ct == 2)
                launch_pdl(mx_mmvq_cpasync_kernel<2, 16, 3, 16>, grid, dim3(512), 0, s, w, x, y, n_in, (int64_t) ld_y,
                           ncols);
            else
                launch_pdl(mx_mmvq_cpasync_kernel<4, 8, 3, 16>, grid, dim3(256), 0, s, w, x, y, n_in, (int64_t) ld_y,
                           ncols);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("native MXFP8 cp.async MMVQ launch: ") + cudaGetErrorString(e));
            return;
        }
        const int sms = dev.sms;
        const int blocks = row_blocks * y_tiles;
        // Wave-fit warp and row-block selection from SM count and K length:
        // - <= sms/4 blocks with long K (ct==1): 8 rows/block x 32 warps doubles active SM occupancy.
        // - <= sms blocks with long K: 32 warps/block fills a single wave at 1 block/SM.
        // - <= 2*sms blocks (nb>=48) or multi-wave rows of nb>=96: 16 warps/block fits 2 blocks/SM in one wave and
        //   widens contiguous per-row bursts without spilling into a partial 32-warp tail wave (a [18432 x 3072] at
        //   T=1: 41.0 -> 38.9 us; [3072 x 1536]: 8.2 -> 6.1 us; a [262144 x 3072] head: 537 -> 500 us).
        const bool narrow_32w = ct == 1 && nb >= 128 && sms > 0 && blocks <= sms / 4;
        const bool wide_32w = ct <= 2 && nb >= 128 && sms > 0 && blocks <= sms;
        const bool mid_16w = ct <= 2 && sms > 0 && ((blocks <= 2 * sms && nb >= 48) || nb >= 96);
        if (ct == 1) {
            if (narrow_32w) {
                const dim3 grid8((unsigned) (n_out / 8), (unsigned) y_tiles);
                launch_pdl(mx_mmvq_kernel<46, 1, 32, false, 8>, grid8, dim3(1024), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
            } else if (wide_32w) {
                launch_pdl(mx_mmvq_kernel<46, 1, 32, false, 16>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
            } else if (sms > 0 && blocks <= 3 * sms && n_out == 3072 && n_in == 1536) {
                // Three full iterations for the short output projection (fits in one wave up to 3 blocks/SM).
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 16, 1536>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
            } else if (mid_16w && n_out == 3072 && (n_in == 12288 || ((n_in == 4096 || n_in == 6144) && ncols <= 4))) {
                // Spread longer rows over more blocks without changing which warps sum a row.
                const dim3 grid8((unsigned) (n_out / 8), (unsigned) y_tiles);
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 8>, grid8, dim3(512), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
            } else if (mid_16w && n_in == 3072) {
                // Six full iterations per warp. Keep the same two accumulation chains and reduction.
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 16, 3072>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
            } else if (mid_16w) {
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
            } else {
                launch_pdl(mx_mmvq_kernel<46, 1, 8, false, 16>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
            }
        } else if (ct == 2) {
            if (wide_32w) {
                launch_pdl(mx_mmvq_kernel<46, 2, 32, false, 16>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
            } else if (mid_16w) {
                launch_pdl(mx_mmvq_kernel<46, 2, 16, false, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
            } else {
                launch_pdl(mx_mmvq_kernel<46, 2, 8, false, 16>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
            }
        } else {
            launch_pdl(mx_mmvq_kernel<46, 4, 8, false, 16>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
        }
    } else if constexpr (TY == 39) {
        const int sms = device_info(s).sms;
        const int blocks = row_blocks * y_tiles;
        const bool mid_16w = ct <= 2 && sms > 0 && ((blocks <= 2 * sms && nb >= 48) || nb >= 96);
        if (ct == 1) {
            if (mid_16w) launch_pdl(mx_mmvq_kernel<39, 1, 16, false>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
            else launch_pdl(mx_mmvq_kernel<39, 1, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
        } else if (ct == 2) {
            if (mid_16w) launch_pdl(mx_mmvq_kernel<39, 2, 16, false>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
            else launch_pdl(mx_mmvq_kernel<39, 2, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
        } else {
            launch_pdl(mx_mmvq_kernel<39, 4, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
        }
    } else {
        const bool aligned16 = (reinterpret_cast<uintptr_t>(weights) & 15) == 0;
        if (ct == 1) {
            if (aligned16 && nb >= 128)
                launch_pdl(mx_mmvq_kernel<30, 1, 32, true>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
            else if (aligned16)
                launch_pdl(mx_mmvq_kernel<30, 1, 8, true>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
            else
                launch_pdl(mx_mmvq_kernel<30, 1, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
        } else if (ct == 2) {
            if (aligned16)
                launch_pdl(mx_mmvq_kernel<30, 2, 8, true>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
            else
                launch_pdl(mx_mmvq_kernel<30, 2, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
        } else {
            launch_pdl(mx_mmvq_kernel<30, 4, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ld_y, ncols);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 / BF16 MMVQ launch: ") + cudaGetErrorString(e));
}

template <int TY>
void launch_pair(const void* weights0, const void* weights1, const void* x_q8_1, float* y0, float* y1, int n_in,
                 int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ requires n_in a positive multiple of 128");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ requires n_out a multiple of 16");
    if (ncols <= 0) throw std::invalid_argument("native MXFP8 paired MMVQ requires ncols > 0");
    if (!weights0 || !weights1 || !x_q8_1 || !y0 || !y1 || (reinterpret_cast<uintptr_t>(weights0) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(weights1) & 7) != 0 || (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(y0) & 3) != 0 || (reinterpret_cast<uintptr_t>(y1) & 3) != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const int row_blocks = n_out / kRowsPerBlock;
    const int y_tiles = (ncols + 8 * ct - 1) / (8 * ct);
    const int nb = n_in / 32;
    const auto s = static_cast<cudaStream_t>(stream);
    const int sms = device_info(s).sms;
    const int blocks = 2 * row_blocks * y_tiles;
    const bool wide_32w = ct <= 2 && nb >= 128 && sms > 0 && blocks <= sms;
    const bool mid_16w = ct <= 2 && sms > 0 && ((blocks <= 2 * sms && nb >= 48) || nb >= 96);
    const dim3 grid((unsigned) row_blocks, 2u, (unsigned) y_tiles);
    const auto* w0 = static_cast<const uint8_t*>(weights0);
    const auto* w1 = static_cast<const uint8_t*>(weights1);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    if (ct == 1) {
        if (wide_32w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 32>, grid, dim3(1024), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else if (mid_16w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 16>, grid, dim3(512), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    } else if (ct == 2) {
        if (wide_32w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 32>, grid, dim3(1024), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else if (mid_16w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 16>, grid, dim3(512), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    } else {
        launch_pdl(mx_mmvq_pair_kernel<TY, 4, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("native MXFP8 paired MMVQ launch: ") + cudaGetErrorString(e));
}

template <int TY>
void launch_grouped(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_groups, int ncols,
                    void* stream) {
    if (n_in <= 0 || n_in % (TY == 46 ? 128 : 32) != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_in a positive multiple of 128");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_out a multiple of 16");
    if (n_groups <= 0 || n_groups > 65535)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_groups in 1..65535");
    if (ncols <= 0) throw std::invalid_argument("native MXFP8 grouped MMVQ requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const dim3 grid((unsigned) (n_out / kRowsPerBlock), (unsigned) n_groups,
                    (unsigned) ((ncols + 8 * ct - 1) / (8 * ct)));
    const dim3 threads(256);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ct == 1) launch_pdl(mx_mmvq_grouped_kernel<TY, 1>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    else if (ct == 2) launch_pdl(mx_mmvq_grouped_kernel<TY, 2>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    else launch_pdl(mx_mmvq_grouped_kernel<TY, 4>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 grouped MMVQ launch: ") + cudaGetErrorString(e));
}

// Activations repacked for the packed MMVQ: one record of 72 words for each (32-value block u, 8-column tile) at record
// u * ntiles + tile: [0, 64) the {word 1 + t, word 5 + t} of the Q8_1 block of column 8 tile + g for lane (g, t) at word
// (4 g + t) * 2, then [64, 72) the 8 columns' block scales as floats. Columns past ncols are zero, as the plain kernel reads them.
__global__ void __launch_bounds__(64) mx_pack_act_kernel(const uint32_t* __restrict__ X, uint32_t* __restrict__ P, int ncols,
                                                         int ntiles, int64_t xw) {
    const int rec = blockIdx.x, u = rec / ntiles, tile = rec % ntiles, i = threadIdx.x;
    uint32_t* out = P + (int64_t) rec * 72;
    if (i < 32) {
        const int g = i >> 2, t = i & 3, col = tile * 8 + g;
        uint32_t q0 = 0, q1 = 0;
        if (col < ncols) {
            q0 = X[col * xw + 9 * u + 1 + t];
            q1 = X[col * xw + 9 * u + 5 + t];
        }
        out[2 * i] = q0;
        out[2 * i + 1] = q1;
    } else if (i < 40) {
        const int col = tile * 8 + (i - 32);
        float d = 0.0f;
        if (col < ncols) d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(X + col * xw + 9 * u)[0]));
        out[64 + (i - 32)] = __float_as_uint(d);
    }
}

void check_packed(int n_in, int ncols) {
    if (n_in <= 0 || n_in % 128 != 0) throw std::invalid_argument("native MXFP8 packed MMVQ requires n_in a positive multiple of 128");
    if (ncols <= 0) throw std::invalid_argument("native MXFP8 packed MMVQ requires ncols > 0");
}

#include "native_mmvq_mx_ext.cuh"

}  // namespace

size_t native_mxfp8_packed_bytes(int n_in, int ncols) {
    check_packed(n_in, ncols);
    return (size_t) (n_in / 32) * (size_t) ((ncols + 7) / 8) * 288;
}

void native_mxfp8_pack_act(const void* x_q8_1, void* packed, int n_in, int ncols, void* stream) {
    check_packed(n_in, ncols);
    if (!x_q8_1 || !packed || (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(packed) & 15) != 0)
        throw std::invalid_argument("native MXFP8 pack: null or misaligned pointer");
    const int nb = n_in / 32, ntiles = (ncols + 7) / 8;
    mx_pack_act_kernel<<<nb * ntiles, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint32_t*>(x_q8_1), static_cast<uint32_t*>(packed), ncols, ntiles, (int64_t) nb * 9);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 pack launch: ") + cudaGetErrorString(e));
}

void native_mxfp8_mmvq_packed(const void* weights, const void* packed, float* y, int n_in, int n_out, int ncols, void* stream) {
    check_packed(n_in, ncols);
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 packed MMVQ requires n_out a multiple of 16");
    if (!weights || !packed || !y || (reinterpret_cast<uintptr_t>(weights) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(packed) & 15) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("native MXFP8 packed MMVQ: null or misaligned pointer");
    const dim3 grid((unsigned) (n_out / kRowsPerBlock), (unsigned) ((ncols + 31) / 32));
    launch_pdl(mx_mmvq_kernel<46, 4, 8, false, 16, 0, false, true>, grid, dim3(256), 0, static_cast<cudaStream_t>(stream),
               static_cast<const uint8_t*>(weights), static_cast<const uint32_t*>(packed), y, n_in, n_out, n_out, ncols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 packed MMVQ launch: ") + cudaGetErrorString(e));
}

bool native_mxfp8_pairs(uint8_t* weights, int n_in, void* scratch, size_t bytes, bool& packed) {
    packed = false;
    if (n_in != 2048 && n_in != 4096 && n_in != 6144 && n_in != 12288) return true;
    const size_t size = 3072ull * (size_t) (n_in / 128) * kMxBlock;
    if (!scratch || bytes < size + sizeof(unsigned)) return true;
    auto* dst = static_cast<uint8_t*>(scratch);
    auto* flag = reinterpret_cast<unsigned*>(dst + size);
    if (cudaMemset(flag, 0, sizeof(unsigned)) != cudaSuccess) return false;
    pair_layout<<<dim3(192, (unsigned) (n_in / 256)), 256>>>(weights, dst, n_in, flag);
    unsigned invalid = 1;
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpy(&invalid, flag, sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    if (invalid) return true;
    if (cudaMemcpy(weights, dst, size, cudaMemcpyDeviceToDevice) != cudaSuccess) return false;
    packed = true;
    return true;
}

void native_mxfp8_paired_mmvq(const uint8_t* w, const void* xq, float* y, int n_in, int ncols, void* stream) {
    if ((n_in != 2048 && n_in != 4096 && n_in != 6144 && n_in != 12288) || ncols < 1 || ncols > 32)
        throw std::invalid_argument("invalid paired MXFP8 window");
    const auto* x = static_cast<const uint32_t*>(xq);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ncols <= 4) {
        if (n_in == 2048)       launch_pdl(pair_down<2048>, dim3(192), dim3(512), 0, s, w, x, y, ncols);
        else if (n_in == 4096)  launch_pdl(pair_down<4096>, dim3(192), dim3(512), 0, s, w, x, y, ncols);
        else if (n_in == 6144)  launch_pdl(pair_down<6144>, dim3(192), dim3(512), 0, s, w, x, y, ncols);
        else                    launch_pdl(pair_down<12288>, dim3(192), dim3(512), 0, s, w, x, y, ncols);
    } else if (ncols <= 8) {
        launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 16, 0, true>, dim3(192), dim3(512), 0, s, w, x, y, n_in, 3072, 3072, ncols);
    } else if (ncols <= 16) {
        launch_pdl(mx_mmvq_kernel<46, 2, 16, false, 16, 0, true>, dim3(192), dim3(512), 0, s, w, x, y, n_in, 3072, 3072, ncols);
    } else {
        launch_pdl(mx_mmvq_kernel<46, 4, 8, false, 16, 0, true>, dim3(192), dim3(256), 0, s, w, x, y, n_in, 3072, 3072, ncols);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("paired MXFP8 MMVQ launch: ") + cudaGetErrorString(e));
}

bool native_mxfp8_full32(const uint8_t* w, const void* xq, float* y, int K, int rows, bool paired,
                         void* scratch, size_t bytes, void* stream) {
    if (!w || !xq || !scratch || !y || (rows % 16) != 0 || K <= 0 || bytes < (size_t) K * 36 ||
        (reinterpret_cast<uintptr_t>(scratch) & 127u) || (reinterpret_cast<uintptr_t>(w) & 7u) ||
        (reinterpret_cast<uintptr_t>(xq) & 3u) || (reinterpret_cast<uintptr_t>(y) & 3u))
        return false;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* x = static_cast<const uint32_t*>(xq);
    if (K == 3072 && !paired && rows >= 2048 && rows <= 262144) {
        product32<3072, false, 16>(w, x, y, rows, scratch, s);
    } else if (rows == 3072 && K == 1536 && !paired) {
        product32<1536, false, 8>(w, x, y, rows, scratch, s);
    } else if (rows == 3072 && K == 2048 && !paired) {
        product32<2048, false, 8>(w, x, y, rows, scratch, s);
    } else if (rows == 3072 && K == 2048 && paired) {
        product32<2048, true, 8>(w, x, y, rows, scratch, s);
    } else if (rows == 3072 && K == 4096 && !paired) {
        product32<4096, false, 16>(w, x, y, rows, scratch, s);
    } else if (rows == 3072 && K == 4096 && paired) {
        product32<4096, true, 8>(w, x, y, rows, scratch, s);
    } else if (rows == 3072 && K == 6144 && !paired) {
        product32<6144, false, 16>(w, x, y, rows, scratch, s);
    } else if (rows == 3072 && K == 6144 && paired) {
        product32<6144, true, 8>(w, x, y, rows, scratch, s);
    } else if (rows == 3072 && K == 12288 && paired) {
        product32<12288, true, 8>(w, x, y, rows, scratch, s);
    } else {
        return false;
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("MXFP8 full32 launch: ") + cudaGetErrorString(e));
    return true;
}

void native_mxfp8_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch<46>(weights, x_q8_1, y, n_in, n_out, n_out, ncols, stream);
}

void native_mxfp8_mmvq_strided(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ld_y,
                               int ncols, void* stream) {
    launch<46>(weights, x_q8_1, y, n_in, n_out, ld_y, ncols, stream);
}

void native_mxfp8_mmvq_pair(const void* weights0, const void* weights1, const void* x_q8_1, float* y0, float* y1,
                            int n_in, int n_out, int ncols, void* stream) {
    launch_pair<46>(weights0, weights1, x_q8_1, y0, y1, n_in, n_out, ncols, stream);
}

void native_mxfp8_mmvq_grouped(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_groups,
                               int ncols, void* stream) {
    launch_grouped<46>(weights, x_q8_1, y, n_in, n_out, n_groups, ncols, stream);
}

void native_mxfp8_mmvq_rows(const void* weights, const void* x_q8_1, int n_in, const int* list, const int* count, int cap,
                            int ncols, float* y, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0 || cap <= 0 || cap % 16 != 0 || ncols <= 0)
        throw std::invalid_argument("native_mxfp8_mmvq_rows: n_in a multiple of 128, cap a multiple of 16");
    launch_pdl(mx_mmvq_rows_kernel, dim3((unsigned) (cap / 16), (unsigned) ncols), dim3(512), 0, (cudaStream_t) stream,
               (const uint8_t*) weights, (const uint32_t*) x_q8_1, n_in, list, count, cap, y);
}

void native_mxfp8_mmvq_relu2_q8_1(const void* weights, const void* x_q8_1, void* q_out, int n_in, int n_out, int ncols,
                                  float cap, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0 || n_out <= 0 || n_out % 32 != 0 || ncols < 1 || ncols > kMxEpiMaxCols)
        throw std::invalid_argument("native_mxfp8_mmvq_relu2_q8_1: n_in a multiple of 128, n_out of 32, ncols 1..16");
    if (!weights || !x_q8_1 || !q_out || (reinterpret_cast<uintptr_t>(weights) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(q_out) & 7) != 0 ||
        q_out == x_q8_1)
        throw std::invalid_argument("native_mxfp8_mmvq_relu2_q8_1: null, misaligned or aliased pointer");
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    auto* q = static_cast<uint8_t*>(q_out);
    const auto s = static_cast<cudaStream_t>(stream);
    const MxDeviceInfo dev = device_info(s);
    if (dev.integrated && (n_in % 512 == 0) && (reinterpret_cast<uintptr_t>(w) & 15) == 0) {
        if (ncols <= 8)
            launch_pdl(mx_mmvq_cpasync_relu2_q8_1_kernel<1, 8, 3>, dim3((unsigned) (n_out / 32)), dim3(256), 0, s, w,
                       x, q, n_in, n_out, ncols, cap);
        else
            launch_pdl(mx_mmvq_cpasync_relu2_q8_1_kernel<2, 8, 3>, dim3((unsigned) (n_out / 32)), dim3(256), 0, s, w,
                       x, q, n_in, n_out, ncols, cap);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("native MXFP8 cp.async relu2_q8_1 launch: ") + cudaGetErrorString(e));
        return;
    }
#define RELU2_GO(CT, WPB) launch_pdl(mx_mmvq_relu2_q8_1_kernel<CT, WPB, 1>, dim3((unsigned) (n_out / 32)), \
                                     dim3(64 * WPB), 0, s, w, x, q, n_in, n_out, ncols, cap)
    // two 16-row groups of 16 warps (8 below 96 blocks of K)
    if (n_in / 32 >= 96) { if (ncols <= 8) RELU2_GO(1, 16); else RELU2_GO(2, 16); }
    else { if (ncols <= 8) RELU2_GO(1, 8); else RELU2_GO(2, 8); }
#undef RELU2_GO
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("native_mxfp8_mmvq_relu2_q8_1 launch: ") + cudaGetErrorString(e));
}

void native_mxfp4_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch<39>(weights, x_q8_1, y, n_in, n_out, n_out, ncols, stream);
}

void native_mxfp4_mmvq_relu2_q8_1(const void* weights, const void* x_q8_1, void* q_out, int n_in, int n_out, int ncols,
                                  float cap, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0 || n_out <= 0 || n_out % 32 != 0 || ncols < 1 || ncols > kMxEpiMaxCols)
        throw std::invalid_argument("native_mxfp4_mmvq_relu2_q8_1: n_in a multiple of 128, n_out of 32, ncols 1..16");
    if (!weights || !x_q8_1 || !q_out || (reinterpret_cast<uintptr_t>(weights) & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(q_out) & 7) != 0 ||
        q_out == x_q8_1)
        throw std::invalid_argument("native_mxfp4_mmvq_relu2_q8_1: null, misaligned or aliased pointer");
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    auto* q = static_cast<uint8_t*>(q_out);
    const auto s = static_cast<cudaStream_t>(stream);
#define RELU2_W4(CT, WPB) launch_pdl(mx_mmvq_relu2_q8_1_kernel<CT, WPB, 0, 39>, dim3((unsigned) (n_out / 32)), \
                                     dim3(64 * WPB), 0, s, w, x, q, n_in, n_out, ncols, cap)
    if (n_in / 32 >= 96) { if (ncols <= 8) RELU2_W4(1, 16); else RELU2_W4(2, 16); }
    else { if (ncols <= 8) RELU2_W4(1, 8); else RELU2_W4(2, 8); }
#undef RELU2_W4
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("native_mxfp4_mmvq_relu2_q8_1 launch: ") + cudaGetErrorString(e));
}

void native_bf16_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch<30>(weights, x_q8_1, y, n_in, n_out, n_out, ncols, stream);
}

}  // namespace basalt::kernels
