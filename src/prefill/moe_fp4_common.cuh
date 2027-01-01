// src/prefill/moe_fp4_common.cuh - what every part of moe_fp4.cu shares: the tile constants, the error check, the
// shared-memory address, ldmatrix, the block-scaled MMA wrapper, cp.async and the tile swizzle.
#pragma once

#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::prefill::fp4 {
namespace {

constexpr int kRowsPerBlock = 128;
constexpr int kKTile = 128;                         // values per pipeline stage
constexpr int kStages = 4;
constexpr int kACodeBytes = kTileTokens * kKTile / 2;   // 4096
constexpr int kAScaleBytes = kTileTokens * kKTile / 16; // 512
constexpr int kAStage = kACodeBytes + kAScaleBytes;     // 4608
constexpr int kBRowBytes = kKTile / 64 * 36;            // 72
constexpr int kBRowStride = 80;                         // 16B-aligned row stride in smem (allows 8B alignment shift, conflict-free)
constexpr int kBStage = kRowsPerBlock * kBRowStride;    // 10240
constexpr int kBlockTiles = 2;                          // 64-token tiles per GEMM block
// TWO: a stage holds both activation terms of its 128 columns and the weights once, three stages (99 KB a block at most)
template <int TM> __host__ __device__ constexpr int stages() { return TM == 1 ? kStages : 3; }
template <int TM> __host__ __device__ constexpr int smem_bytes() { return stages<TM>() * (TM * kBlockTiles * kAStage + kBStage); }
constexpr int kThreads = 256;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill fp4: %s: %s", what, cudaGetErrorString(e));
        core::end_engine(1);
    }
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// c += A (16 tokens x 64 values, E2M1 with a UE4M3 scale per 16) * B (64 x 8 weight rows, same format)
__device__ __forceinline__ void mma_fp4(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                        unsigned sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
    // Below compute capability 12 there is no warp-level block-scaled FP4 MMA: convert each E2M1 pair to FP16
    // and take the same dot product on the plain m16n8k16 FP16 MMA, then apply the UE4M3 scales in FP32.
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int base = g << 2;
    auto cvt_e2m1x2 = [](unsigned byte_val) -> unsigned {
        unsigned r;
        asm("{ .reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b; }" : "=r"(r) : "r"(byte_val));
        return r;
    };
    auto ue4m3 = [](unsigned byte_val) -> float {
        const unsigned e = (byte_val >> 3) & 0xFu;
        const unsigned m = byte_val & 0x7u;
        if (e == 0u) return ldexpf((float) m, -9);
        if (e == 15u && m == 7u) return 0.0f;
        return ldexpf((float) (8u + m), (int) e - 10);
    };
    const unsigned sa_lo = __shfl_sync(0xffffffffu, sfa, base | 0);
    const unsigned sa_hi = __shfl_sync(0xffffffffu, sfa, base | 1);
    const unsigned sb_0 = __shfl_sync(0xffffffffu, sfb, (2 * t) << 2);
    const unsigned sb_1 = __shfl_sync(0xffffffffu, sfb, (2 * t + 1) << 2);
    const unsigned sh = (unsigned) (t * 8);
    auto step = [&](int chunk, unsigned a_lo, unsigned a_hi, unsigned b_w, int src_t0) {
        const unsigned af0 = cvt_e2m1x2((__shfl_sync(0xffffffffu, a_lo, base | src_t0) >> sh) & 0xFFu);
        const unsigned af1 = cvt_e2m1x2((__shfl_sync(0xffffffffu, a_hi, base | src_t0) >> sh) & 0xFFu);
        const unsigned af2 = cvt_e2m1x2((__shfl_sync(0xffffffffu, a_lo, base | (src_t0 + 1)) >> sh) & 0xFFu);
        const unsigned af3 = cvt_e2m1x2((__shfl_sync(0xffffffffu, a_hi, base | (src_t0 + 1)) >> sh) & 0xFFu);
        const unsigned bf0 = cvt_e2m1x2((__shfl_sync(0xffffffffu, b_w, base | src_t0) >> sh) & 0xFFu);
        const unsigned bf1 = cvt_e2m1x2((__shfl_sync(0xffffffffu, b_w, base | (src_t0 + 1)) >> sh) & 0xFFu);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                     : "r"(af0), "r"(af1), "r"(af2), "r"(af3), "r"(bf0), "r"(bf1));
        const unsigned shift = (unsigned) (chunk * 8);
        const float sa0 = ue4m3((sa_lo >> shift) & 0xFFu);
        const float sa1 = ue4m3((sa_hi >> shift) & 0xFFu);
        const float sb0 = ue4m3((sb_0 >> shift) & 0xFFu);
        const float sb1 = ue4m3((sb_1 >> shift) & 0xFFu);
        c[0] += d0 * (sa0 * sb0);
        c[1] += d1 * (sa0 * sb1);
        c[2] += d2 * (sa1 * sb0);
        c[3] += d3 * (sa1 * sb1);
    };
    step(0, a[0], a[1], b0, 0);
    step(1, a[0], a[1], b0, 2);
    step(2, a[2], a[3], b1, 0);
    step(3, a[2], a[3], b1, 2);
#else
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId),
                   "r"(sfb), "h"(kId), "h"(kId));
#endif
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// the byte of a 64-byte tile row holding logical byte lb of row rr: the four 16-byte chunks rotate with the row so
// that eight rows of an ldmatrix read different banks
__device__ __forceinline__ int swz(int rr, int lb) { return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15); }

}  // namespace
}  // namespace basalt::prefill::fp4
