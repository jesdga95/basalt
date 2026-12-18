// src/kernels/cuda/native_mmvq_mx.cu - native_mmvq for MXFP8 (type 46) and BF16 (type 30) rows on tensor cores, against
// the Q8_1 activations of every other native_mmvq type (see include/basalt/kernels/native_mmvq.hpp).
//
// The arithmetic of nvfp4_grouped_mma.cuh's MXFP8 experts (mx_tile_mma): a block of 8 or 16 weight rows, its 8 logical
// warps taking the rows' 32-value blocks u = w + 8 j in turn; each block is two k16 MMAs from zero on exact operands
// (E4M3 codes and int8 values as f16, or BF16 weights and int8 values as bf16), then added as (d_x d_w) times that to
// one of four fp32 chains (j mod 4). Each logical warp's chains are added as (c0 + c2) + (c1 + c3), the warps as
// ((w0 + w4) + (w2 + w6)) + ((w1 + w5) + (w3 + w7)). A 16-warp block pairs (c0, c2) on warps 0..7 and (c1, c3) on
// warps 8..15; a 32-warp block splits all four chains across four physical warps per logical warp (wp = 8 c + w). All
// variants replay the exact same tree, so every output is bitwise identical across warp counts, row block sizes, load
// widths, and column counts.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "mx_mma.cuh"
#include "native_mmvq_mx_epilogue.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int kMxBlock = 132;   // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes
constexpr int kRowsPerBlock = 16;

template <int TY>
__host__ __device__ constexpr int64_t row_bytes(int n_in) {
    return TY == 46 ? (int64_t) n_in / 128 * kMxBlock : (int64_t) n_in * 2;
}

int device_sms(cudaStream_t stream) {
    static std::atomic<int> known[64];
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
        return 0;
    }
    if (dev < 0 || dev >= 64) return 0;
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            v = sms;
        } else {
            (void) cudaGetLastError();
            v = -1;
        }
        known[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}

bool device_is_integrated_mx(cudaStream_t stream) {
    static std::atomic<int> known[64];
    int dev = -1;
#if CUDART_VERSION >= 12080
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            if (cudaStreamGetDevice(stream, &dev) != cudaSuccess) { (void) cudaGetLastError(); dev = -1; }
        }
    }
#else
    (void) stream;
#endif
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int integ = 0;
        v = (cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev) == cudaSuccess && integ != 0) ? 1 : -1;
        known[dev].store(v, std::memory_order_release);
    }
    return v > 0;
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

/// Stage: rows [row0, row0 + RPB) of `w_base` times columns [col0, col0 + 8 CT) of `x_base` (column c at
/// `x_base + c * x_col_words`), written to `y_base + (col0 + col) * y_col_stride + row0 + row`.
/// WPB is 8 (4 chains/warp), 16 (2 chains/warp), or 32 (1 chain/warp); RPB is 8 or 16 rows/block.
/// BF16_U4 uses 16-byte cache-streaming loads for BF16. GATHER: the block's rows are w_base's rows gather[row0 + i]
/// (written at row0 + i as before), each the bits it has in place.
/// STAGE > 0 (MXFP8, non-gather, non-paired): stages the first STAGE iterations of read-only weight loads before
/// pdl_wait() using plain __ldg, then consumes them after pdl_wait() before entering the main loop at m = STAGE.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16, bool GATHER = false, bool COHERENT_X = false,
          int STAGE = 0, bool PAIRS = false>
__device__ __forceinline__ void mx_mmvq_stage(const uint8_t* __restrict__ w_base, const uint32_t* x_base,
                                              float* __restrict__ y_base, int n_in, int ncols, int64_t x_col_words,
                                              int64_t y_col_stride, int row0, int col0, int tid, float* s_part,
                                              const int* __restrict__ gather = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WPB == 8 || WPB == 16 || WPB == 32);
    static_assert(RPB == 8 || RPB == 16);
    static_assert(STAGE >= 0 && STAGE <= 4);
    static_assert(STAGE == 0 || (TY == 46 && !GATHER && !PAIRS));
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
                if constexpr (RPB == 16) {
                    const uint8_t* bb = wrb + (int64_t) (u >> 2) * kMxBlock;
                    const uint8_t* qb = bb + 4 + 32 * (u & 3) + 4 * t;
                    st[k].wb0 = __ldg(reinterpret_cast<const uint32_t*>(qb));
                    st[k].wb1 = __ldg(reinterpret_cast<const uint32_t*>(qb + 16));
                    st[k].sb = __ldg(bb + (u & 3));
                }
            }
        }
        // Pin staged weight loads before pdl_wait() so they are not sunk past ACQBULK.
#pragma unroll
        for (int k = 0; k < kStage; ++k) {
            if constexpr (RPB == 16) {
                asm volatile("" : "+r"(st[k].wa0), "+r"(st[k].wa1), "+r"(st[k].sa),
                                  "+r"(st[k].wb0), "+r"(st[k].wb1), "+r"(st[k].sb) :: "memory");
            } else {
                asm volatile("" : "+r"(st[k].wa0), "+r"(st[k].wa1), "+r"(st[k].sa) :: "memory");
            }
        }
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
            const float dwa = mxmma::ue8m0_f32(st[m].sa);
            [[maybe_unused]] float dwb = 1.0f;
            if constexpr (RPB == 16) {
                a0[1] = mxmma::e4m3x2_half2(st[m].wb0);
                a0[3] = mxmma::e4m3x2_half2(st[m].wb0 >> 16);
                a1[1] = mxmma::e4m3x2_half2(st[m].wb1);
                a1[3] = mxmma::e4m3x2_half2(st[m].wb1 >> 16);
                dwb = mxmma::ue8m0_f32(st[m].sb);
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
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
                if constexpr (RPB == 16) {
                    acc[ct][s][2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc[ct][s][2]);
                    acc[ct][s][3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc[ct][s][3]);
                }
            }
        }
    }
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
            const uint32_t q0 = xg[ct] ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 1 + t) : 0u;
            const uint32_t q1 = xg[ct] ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 5 + t) : 0u;
            const float d0 =
                x0[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
            const float d1 =
                x1[ct] ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mx_cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void mx_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void mx_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
#endif

// Coalesced 16-byte cp.async.ca pipelined MXFP8 MMVQ stage for integrated GPUs.
// Requires n_in % 512 == 0 and 16-byte aligned weights so each 4-superblock chunk (528 B = 33 x 16 B)
// stages contiguously per row into shared memory while preserving mx_mmvq_stage's exact MMA and FP32
// reduction order.
template <int CT, int WPB, int STAGES>
__device__ __forceinline__ void mx_mmvq_cpasync_stage(const uint8_t* __restrict__ w_base,
                                                      const uint32_t* __restrict__ x_base,
                                                      float* __restrict__ y_base, int n_in, int n_out, int ncols,
                                                      int row0, int col0, int tid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WPB == 16 || WPB == 8);
    constexpr int RPB = 16;
    constexpr int kChunkBytes = 4 * kMxBlock;   // 528 B = 33 x 16 B
    constexpr int kStrideU32 = 140;             // 560 B: 16B-aligned, stride mod 32 == 12 avoids bank conflicts
    constexpr int kThreads = 32 * WPB;
    constexpr int kChains = 32 / WPB;
    __shared__ union {
        alignas(16) uint32_t s_w[STAGES][RPB][kStrideU32];
        float s_part[8 * RPB * (WPB + 1)];
    } smem;

    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wp_lo = wp & 7, wp_hi = wp >> 3;
    const int nb = n_in / 32;
    const int n_chunks = n_in / 512;
    const int64_t rb = (int64_t) n_chunks * kChunkBytes;
    const int64_t x_col_words = (int64_t) nb * 9;
    const uint8_t* w0 = w_base + (int64_t) row0 * rb;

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

    float acc[CT][kChains][4] = {};
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto issue_chunk = [&](int chunk_idx, int stage) {
        if (chunk_idx >= n_chunks) return;
#pragma unroll
        for (int r = wp; r < RPB; r += WPB) {
            const uint8_t* src = w0 + (int64_t) r * rb + (int64_t) chunk_idx * kChunkBytes;
            uint8_t* dst = reinterpret_cast<uint8_t*>(smem.s_w[stage][r]);
            mx_cp_async_ca_16(dst + lane * 16, src + lane * 16);
            if (lane == 0) mx_cp_async_ca_16(dst + 512, src + 512);
        }
    };

#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        issue_chunk(st, st);
        mx_cp_async_commit();
    }

    for (int ch = 0; ch < n_chunks; ++ch) {
        issue_chunk(ch + STAGES - 1, (ch + STAGES - 1) % STAGES);
        mx_cp_async_commit();
        mx_cp_async_wait<STAGES - 1>();
        __syncthreads();

        const int stage = ch % STAGES;
        constexpr int kSubIters = 16 / WPB;
#pragma unroll
        for (int si = 0; si < kSubIters; ++si) {
            const int u_in_chunk = wp + WPB * si;
            const int u = ch * 16 + u_in_chunk;
            const int sb = u_in_chunk >> 2;
            const int sub = u_in_chunk & 3;

            const uint32_t* ba = smem.s_w[stage][g] + sb * 33;
            const uint32_t wa0 = ba[1 + 8 * sub + t];
            const uint32_t wa1 = ba[1 + 8 * sub + 4 + t];
            const uint32_t* bb = smem.s_w[stage][8 + g] + sb * 33;
            const uint32_t wb0 = bb[1 + 8 * sub + t];
            const uint32_t wb1 = bb[1 + 8 * sub + 4 + t];
            uint32_t a0[4], a1[4];
            a0[0] = mxmma::e4m3x2_half2(wa0); a0[2] = mxmma::e4m3x2_half2(wa0 >> 16);
            a1[0] = mxmma::e4m3x2_half2(wa1); a1[2] = mxmma::e4m3x2_half2(wa1 >> 16);
            a0[1] = mxmma::e4m3x2_half2(wb0); a0[3] = mxmma::e4m3x2_half2(wb0 >> 16);
            a1[1] = mxmma::e4m3x2_half2(wb1); a1[3] = mxmma::e4m3x2_half2(wb1 >> 16);
            const float dwa = mxmma::ue8m0_f32((ba[0] >> (8 * sub)) & 0xffu);
            const float dwb = mxmma::ue8m0_f32((bb[0] >> (8 * sub)) & 0xffu);

#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                if (ct > 0 && col0 + 8 * ct >= ncols) break;
                const uint32_t q0 = xg[ct] ? __ldg(xg[ct] + 9 * u + 1 + t) : 0u;
                const uint32_t q1 = xg[ct] ? __ldg(xg[ct] + 9 * u + 5 + t) : 0u;
                const float d0 = x0[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
                const float d1 = x1[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
                float c[4];
                uint32_t b00, b01, b10, b11;
                mxmma::s8x4_half2(q0, b00, b01);
                mxmma::s8x4_half2(q1, b10, b11);
                mxmma::mma_f16_k16(c, a0, b00, b01, kZero);
                mxmma::mma_f16_k16(c, a1, b10, b11, c);
                // Select accumulator chain with compile-time indices so acc stays in registers (zero local spill).
                const float s0 = __fmul_rn(d0, dwa), s1 = __fmul_rn(d1, dwa);
                const float s2 = __fmul_rn(d0, dwb), s3 = __fmul_rn(d1, dwb);
                if constexpr (WPB == 16) {
                    if ((ch & 1) == 0) {
                        acc[ct][0][0] = __fmaf_rn(s0, c[0], acc[ct][0][0]);
                        acc[ct][0][1] = __fmaf_rn(s1, c[1], acc[ct][0][1]);
                        acc[ct][0][2] = __fmaf_rn(s2, c[2], acc[ct][0][2]);
                        acc[ct][0][3] = __fmaf_rn(s3, c[3], acc[ct][0][3]);
                    } else {
                        acc[ct][1][0] = __fmaf_rn(s0, c[0], acc[ct][1][0]);
                        acc[ct][1][1] = __fmaf_rn(s1, c[1], acc[ct][1][1]);
                        acc[ct][1][2] = __fmaf_rn(s2, c[2], acc[ct][1][2]);
                        acc[ct][1][3] = __fmaf_rn(s3, c[3], acc[ct][1][3]);
                    }
                } else {
                    if ((ch & 1) == 0) {
                        acc[ct][si][0] = __fmaf_rn(s0, c[0], acc[ct][si][0]);
                        acc[ct][si][1] = __fmaf_rn(s1, c[1], acc[ct][si][1]);
                        acc[ct][si][2] = __fmaf_rn(s2, c[2], acc[ct][si][2]);
                        acc[ct][si][3] = __fmaf_rn(s3, c[3], acc[ct][si][3]);
                    } else {
                        acc[ct][2 + si][0] = __fmaf_rn(s0, c[0], acc[ct][2 + si][0]);
                        acc[ct][2 + si][1] = __fmaf_rn(s1, c[1], acc[ct][2 + si][1]);
                        acc[ct][2 + si][2] = __fmaf_rn(s2, c[2], acc[ct][2 + si][2]);
                        acc[ct][2 + si][3] = __fmaf_rn(s3, c[3], acc[ct][2 + si][3]);
                    }
                }
            }
        }
        __syncthreads();
    }
    mx_cp_async_wait<0>();

#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        if (ct > 0 && col0 + 8 * ct >= ncols) break;
        if (ct > 0) __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int col = 2 * t + (q & 1), row = 8 * (q >> 1) + g;
            float val;
            if constexpr (WPB == 8)
                val = __fadd_rn(__fadd_rn(acc[ct][0][q], acc[ct][2][q]), __fadd_rn(acc[ct][1][q], acc[ct][3][q]));
            else
                val = __fadd_rn(acc[ct][0][q], acc[ct][1][q]);
            smem.s_part[(col * RPB + row) * (WPB + 1) + wp_hi * 8 + wp_lo] = val;
        }
        __syncthreads();
        for (int idx = tid; idx < 8 * RPB; idx += kThreads) {
            const int row = idx & (RPB - 1), col = idx / RPB;
            if (col0 + 8 * ct + col >= ncols) continue;
            const float* p = smem.s_part + (col * RPB + row) * (WPB + 1);
            float wv[8];
#pragma unroll
            for (int w = 0; w < 8; ++w)
                wv[w] = (WPB == 8) ? p[w] : __fadd_rn(p[w], p[8 + w]);
            const float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
            const float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
            y_base[(int64_t) (col0 + 8 * ct + col) * n_out + row0 + row] = __fadd_rn(r0, r1);
        }
    }
#else
    (void) w_base; (void) x_base; (void) y_base; (void) n_in; (void) n_out; (void) ncols;
    (void) row0; (void) col0; (void) tid;
    __trap();
#endif
}

template <int CT, int WPB = 16, int STAGES = 3>
__global__ void __launch_bounds__(32 * WPB)
mx_mmvq_cpasync_kernel(const uint8_t* __restrict__ w_base, const uint32_t* __restrict__ x_base,
                       float* __restrict__ y_base, int n_in, int n_out, int ncols) {
    pdl_launch_dependents();
    pdl_wait();
    mx_mmvq_cpasync_stage<CT, WPB, STAGES>(w_base, x_base, y_base, n_in, n_out, ncols,
                                           (int) blockIdx.x * 16, (int) blockIdx.y * 8 * CT, (int) threadIdx.x);
}

/// Rows [RPB * blockIdx.x, + RPB) times columns [8 CT blockIdx.y, + 8 CT) of the Q8_1 activations X (column c's blocks at
/// X + 9 c (n_in / 32) words). TY 46: block_mxfp8 rows; TY 30: BF16 rows.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16, int Width = 0, bool PAIRS = false>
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
    mx_mmvq_stage<TY, CT, WPB, BF16_U4, RPB, false, (Width == 1536), 0, PAIRS>(
        W, X, Y, n_in, ncols, x_col_words, (int64_t) ld_y, (int) blockIdx.x * RPB, (int) blockIdx.y * 8 * CT,
        (int) threadIdx.x, s_part);
}

/// 32 rows a block as two 16-row groups side by side (thread group h = threadIdx.x / (32 WPB) takes rows
/// [32 blockIdx.x + 16 h, + 16) with mx_mmvq_stage's WPB-warp tree, so every value has native_mxfp8_mmvq's bits), the
/// block's [ncols][32] outputs gathered in shared memory, then the clamped ReLU^2 into the q8_1 codes at q_out (column
/// c's block blockIdx.x at c * n_out / 32), a warp a column.
template <int CT, int WPB, int STAGE>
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
    mx_mmvq_stage<46, CT, WPB, false, 16, false, true, STAGE>(
        W + (int64_t) (row0 + 16 * h) * row_bytes<46>(n_in), X, s_y + 16 * h, n_in, ncols,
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
    if (n_in <= 0 || n_in % (TY == 46 ? 128 : 32) != 0)
        throw std::invalid_argument(TY == 46 ? "native MXFP8 MMVQ requires n_in a positive multiple of 128"
                                             : "native BF16 MMVQ requires n_in a positive multiple of 32");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 / BF16 MMVQ requires n_out a multiple of 16");
    if (ld_y < n_out) throw std::invalid_argument("native MXFP8 / BF16 MMVQ requires ld_y >= n_out");
    if (ncols <= 0) throw std::invalid_argument("native MMVQ requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & 7) != 0 ||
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
        if (device_is_integrated_mx(s) && (n_in % 512 == 0) && (reinterpret_cast<uintptr_t>(w) & 15) == 0 && (ct == 1 || ct == 2 || ct == 4)) {
            if (ct == 1)
                launch_pdl(mx_mmvq_cpasync_kernel<1, 16, 3>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            else if (ct == 2)
                launch_pdl(mx_mmvq_cpasync_kernel<2, 16, 3>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            else
                launch_pdl(mx_mmvq_cpasync_kernel<4, 8, 3>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 cp.async MMVQ launch: ") + cudaGetErrorString(e));
            return;
        }
        const int sms = device_sms(s);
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
    const int sms = device_sms(s);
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

#include "native_mmvq_mx_ext.cuh"

}  // namespace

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

void native_bf16_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch<30>(weights, x_q8_1, y, n_in, n_out, n_out, ncols, stream);
}

}  // namespace basalt::kernels
