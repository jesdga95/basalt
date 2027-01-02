// src/prefill/moe_iq_dev.cuh - Device decoders and INT8 tensor-core kernel template for per-format moe_iq TUs.
#pragma once

#include "moe_iq_internal.hpp"
#include "basalt/kernels/mxfp4_scale.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstdint>
#include <type_traits>

namespace basalt::prefill::iq::detail {

constexpr int MAGIC = 0x4B400000;  // 1.5 * 2^23
constexpr float MAGICF = 12582912.0f;

static_assert(sizeof(block_q2_K) == 84 && sizeof(block_iq1_s) == 50 && sizeof(block_iq2_xxs) == 66 &&
                  sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82 && sizeof(block_iq3_xxs) == 98 &&
                  sizeof(block_iq3_s) == 110 && sizeof(block_mxfp4) == 17,
              "IQ/Q2_K/MXFP4 block sizes");

__host__ __device__ constexpr bool per16(int t) { return t == T_IQ2_XS || t == T_IQ2_S || t == T_Q2_K; }
__host__ __device__ constexpr int grid_bytes(int t) {
    return (t == T_Q2_K || t == T_MXFP4) ? 0
         : t == T_IQ1_S ? 2048 * 4
         : t == T_IQ2_XXS ? 256 * 8
         : t == T_IQ2_XS ? 512 * 8
         : t == T_IQ2_S ? 1024 * 8
         : t == T_IQ3_XXS ? 256 * 4
         : 512 * 4;
}
__host__ __device__ constexpr float dsf(int t) {
    return t == T_Q2_K ? 1.0f : t == T_IQ1_S ? 0.125f : t == T_IQ3_XXS ? 0.25f : t == T_IQ3_S ? 1.0f : 0.125f;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MAGIC));
}
__device__ __forceinline__ void mma16_z(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {0,0,0,0};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}
__device__ __forceinline__ float half_at(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }
__device__ __forceinline__ uint32_t lds32_2a(const uint8_t* sm, uint32_t off) {
    const uint32_t* q = (const uint32_t*) (sm + (off & ~3u));
    return __byte_perm(q[0], q[1], (off & 2u) ? 0x5432u : 0x3210u);
}
__device__ __forceinline__ uint32_t lds32_1a(const uint8_t* sm, uint32_t off) {
    const uint32_t* q = (const uint32_t*) (sm + (off & ~3u));
    return __byte_perm(q[0], q[1], 0x3210u + 0x1111u * (off & 3u));
}
// Decode 4 packed 4-bit E2M1 nibbles (in the low nibbles of each byte of `nib`) to 4 signed int8 values in
// kvalues_fp4 ({0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12}) without memory lookups; __vsub4 avoids carry on -0.
__device__ __forceinline__ uint32_t decode_mxfp4_4(uint32_t nib) {
    const uint32_t m = nib & 0x07070707u;
    const uint32_t t0 = m | (m >> 4);
    const uint32_t sel = __byte_perm(t0, 0u, 0x4420u);
    const uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t mask = ((nib & 0x08080808u) >> 3) * 0xFFu;
    return __vsub4(mag ^ mask, mask);
}
__device__ __forceinline__ uint32_t lds16(const uint8_t* sm, uint32_t off) { return *(const uint16_t*) (sm + off); }
// Two's-complement negate of 4 packed positive bytes (all 5 IQ2/IQ3 grid tables contain only non-zero bytes
// in 1..62, so ~b + 1 never overflows 0xFF and never carries across byte lanes).
__device__ __forceinline__ uint32_t signed4(uint32_t gw, uint32_t nib) {
    const uint32_t s01 = (nib * 0x00204081u) & 0x01010101u;
    return (gw ^ (s01 * 0xFFu)) + s01;
}
__device__ __forceinline__ uint32_t ksign_nib(uint32_t s7, uint32_t hn) {
    return ((s7 >> (4 * hn)) & 15u) | (((uint32_t) __popc(s7) & hn) << 3);
}

template <int T> __device__ __forceinline__ const void* grid_src() {
    if constexpr (T == T_Q2_K || T == T_MXFP4) return nullptr;
    else if constexpr (T == T_IQ1_S) return iq1s_grid_gpu;
    else if constexpr (T == T_IQ2_XXS) return iq2xxs_grid;
    else if constexpr (T == T_IQ2_XS) return iq2xs_grid;
    else if constexpr (T == T_IQ2_S) return iq2s_grid;
    else if constexpr (T == T_IQ3_XXS) return iq3xxs_grid;
    else return iq3s_grid;
}

template <int WT>
__device__ __forceinline__ void decode_subblock(const uint8_t* sm, uint32_t ro, int ib, uint32_t t,
                                                const uint32_t* grid, float ds, uint32_t& lo, uint32_t& hi, float& dw0,
                                                uint32_t& sc_packed) {
    [[maybe_unused]] const uint32_t l = t >> 1, hn = t & 1;
    sc_packed = 0;
    if constexpr (WT == T_Q2_K) {
        (void) grid;
        const uint32_t n128 = (uint32_t) (ib >> 2), sh = 2u * (uint32_t) (ib & 3);
        const uint32_t q0 = lds32_2a(sm, ro + 16 + 32 * n128 + 4 * t);
        const uint32_t q1 = lds32_2a(sm, ro + 32 + 32 * n128 + 4 * t);
        lo = (q0 >> sh) & 0x03030303u;
        hi = (q1 >> sh) & 0x03030303u;
        const uint32_t s0 = sm[ro + 2 * ib], s1 = sm[ro + 2 * ib + 1];
        sc_packed = s0 | (s1 << 8);   // [0..3]=sc0, [4..7]=m0, [8..11]=sc1, [12..15]=m1
        dw0 = ds;
    } else if constexpr (WT == T_IQ1_S) {
        const uint32_t qh = lds16(sm, ro + 34 + 2 * ib);
        const uint32_t ia = sm[ro + 2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8);
        const uint32_t ib2 = sm[ro + 2 + 4 * ib + 2 + l] | (((qh >> (3 * l + 6)) & 7u) << 8);
        const uint32_t sh = 4 * hn;
        const uint32_t bias = (qh & 0x8000u) ? 0x09090909u : 0x07070707u;
        lo = __vsub4(((grid[ia] >> sh) & 0x0F0F0F0Fu) << 3, bias);
        hi = __vsub4(((grid[ib2] >> sh) & 0x0F0F0F0Fu) << 3, bias);
        dw0 = ds * (float) (((qh >> 11) & 0x0Eu) + 1u);
    } else if constexpr (WT == T_IQ3_XXS) {
        const uint32_t qa = sm[ro + 2 + 8 * ib + t], qb = sm[ro + 6 + 8 * ib + t];
        const uint32_t w2 = lds32_2a(sm, ro + 66 + 4 * ib);
        lo = signed4(grid[qa], ksign_nib((w2 >> (7 * l)) & 127u, hn));
        hi = signed4(grid[qb], ksign_nib((w2 >> (7 * l + 14)) & 127u, hn));
        dw0 = ds * (float) (2 * (w2 >> 28) + 1);
    } else if constexpr (WT == T_IQ3_S) {
        const uint32_t qa = sm[ro + 2 + 8 * ib + t], qb = sm[ro + 6 + 8 * ib + t], qh = sm[ro + 66 + ib];
        const uint32_t sa = sm[ro + 74 + 4 * ib + l], sb = sm[ro + 76 + 4 * ib + l];
        lo = signed4(grid[qa | (((qh >> t) & 1u) << 8)], (sa >> (4 * hn)) & 15u);
        hi = signed4(grid[qb | (((qh >> (4 + t)) & 1u) << 8)], (sb >> (4 * hn)) & 15u);
        const uint32_t sc = (sm[ro + 106 + (ib >> 1)] >> (4 * (ib & 1))) & 15u;
        dw0 = ds * (float) (2 * sc + 1);
    } else if constexpr (WT == T_IQ2_XXS) {
        const uint32_t qa = sm[ro + 2 + 8 * ib + l], qb = sm[ro + 4 + 8 * ib + l];
        const uint32_t w1 = lds32_2a(sm, ro + 6 + 8 * ib);
        lo = signed4(grid[2 * qa + hn], ksign_nib((w1 >> (7 * l)) & 127u, hn));
        hi = signed4(grid[2 * qb + hn], ksign_nib((w1 >> (7 * l + 14)) & 127u, hn));
        dw0 = ds * (float) (2 * (w1 >> 28) + 1);
    } else if constexpr (WT == T_IQ2_XS) {
        const uint32_t ca = lds16(sm, ro + 2 + 8 * ib + 2 * l), cb = lds16(sm, ro + 6 + 8 * ib + 2 * l);
        lo = signed4(grid[2 * (ca & 511u) + hn], ksign_nib(ca >> 9, hn));
        hi = signed4(grid[2 * (cb & 511u) + hn], ksign_nib(cb >> 9, hn));
        const uint32_t sc = sm[ro + 66 + ib];
        sc_packed = (2u * (sc & 15u) + 1u) | ((2u * (sc >> 4) + 1u) << 8);
        dw0 = ds;
    } else if constexpr (WT == T_MXFP4) {
        (void) grid;
        (void) ds;
        // ro points to a 4-block (68-byte) 128-value chunk in smem; ib & 3 selects the 32-value block inside it.
        const uint32_t bo = ro + (uint32_t) (ib & 3) * 17u;
        const uint32_t q4 = lds32_1a(sm, bo + 1u + 4u * t);
        lo = decode_mxfp4_4(q4);
        hi = decode_mxfp4_4(q4 >> 4);
        dw0 = mxfp4_scale(sm[bo]);
    } else {  // T_IQ2_S
        const uint32_t qh = sm[ro + 66 + ib];
        const uint32_t qa = sm[ro + 2 + 4 * ib + l] | (((qh >> (2 * l)) & 3u) << 8);
        const uint32_t qb = sm[ro + 4 + 4 * ib + l] | (((qh >> (2 * l + 4)) & 3u) << 8);
        const uint32_t sa = sm[ro + 34 + 4 * ib + l], sb = sm[ro + 36 + 4 * ib + l];
        lo = signed4(grid[2 * qa + hn], (sa >> (4 * hn)) & 15u);
        hi = signed4(grid[2 * qb + hn], (sb >> (4 * hn)) & 15u);
        const uint32_t sc = sm[ro + 74 + ib];
        sc_packed = (2u * (sc & 15u) + 1u) | ((2u * (sc >> 4) + 1u) << 8);
        dw0 = ds;
    }
}
#endif

constexpr int kCodeStride = 144;      // 128 codes + 16 pad
constexpr int kPrefetchDepth = 2;
constexpr int kSmemMax = 99 * 1024;

template <int WT> struct TileCfg {
    // MXFP4 streams 4 independent 32-value blocks (68 B) per c-iteration so it fits under kSmemMax with CG=16.
    static constexpr int RB = (WT == T_MXFP4) ? 68 : block_bytes(WT);
    static constexpr bool P16 = per16(WT);
    static constexpr bool PER_C = (WT == T_MXFP4);
    // Use 16-byte cp.async for all formats except IQ3_S (RB=110); SLOT=64 for IQ1_S (RB=50), 96 for IQ2_S/IQ2_XS/MXFP4.
    static constexpr int CG = (WT == T_IQ3_S) ? 4 : 16;
    static constexpr int SLOT = (WT == T_IQ2_S || WT == T_IQ2_XS || WT == T_MXFP4) ? 96
                              : (RB + CG - 2 <= 64 ? 64 : (RB + CG - 2 <= 80 ? 80 : 112));
    static constexpr int NP = SLOT / CG;
    static constexpr int ACT_PARTS = 12;
    static constexpr int ACT_BYTES = kTileNr * kCodeStride + 4 * kTileNr * 4;
    static constexpr int OFF_RAW = 2 * ACT_BYTES;
    static constexpr int RAWBUF = kOutRows * SLOT;
    static constexpr int OFF_SROW = OFF_RAW + 2 * RAWBUF;
    static constexpr int OFF_GRID = OFF_SROW + kTileNr * 4;
    static constexpr int GSM = OFF_GRID + grid_bytes(WT) + 16 <= kSmemMax ? grid_bytes(WT) : 0;
    static constexpr int OFF_MISC = OFF_GRID + GSM;
    static constexpr int SMEM = OFF_MISC + 16;

    static_assert(SLOT >= RB + CG - 2 && SLOT % CG == 0 && SLOT % 16 == 0 && (RAWBUF % 16 == 0) && SMEM <= kSmemMax,
                  "iq smem");
    static_assert((kOutRows * NP) % kThreads == 0 && (kTileNr * ACT_PARTS) % kThreads == 0, "iq copy");
    static_assert(8 * kTileNr * 4 <= ACT_BYTES, "H scale exchange fits in unused act stage");
};

template <int WT, bool GU>
__global__ void __launch_bounds__(kThreads, 1)
moe_iq_kernel(const Geom geo, int n_expert, const void* const* __restrict__ blobs, const Tables tb,
              const uint8_t* __restrict__ act, const int32_t* __restrict__ src, uint8_t* __restrict__ out,
              float* __restrict__ dm_ptr, const int32_t* __restrict__ base_off, int* __restrict__ ctr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = TileCfg<WT>;
    extern __shared__ __align__(16) uint8_t smem[];
    int* srow = (int*) (smem + C::OFF_SROW);
    int* misc = (int*) (smem + C::OFF_MISC);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2;
    const uint32_t t = lane & 3;

    const uint32_t* gs = (const uint32_t*) grid_src<WT>();
    const uint32_t* sgrid = gs;
    if constexpr (C::GSM > 0) {
        for (int i = tid; i < C::GSM / 4; i += kThreads) ((uint32_t*) (smem + C::OFF_GRID))[i] = gs[i];
        sgrid = (const uint32_t*) (smem + C::OFF_GRID);
    }

    const int K = GU ? geo.n_embd : geo.n_ff;
    const int nc = K >> 7;
    const int nu = C::PER_C ? nc : (nc >> 1);
    const int nfb = (GU ? (2 * geo.n_ff) : geo.n_embd) / kOutRows;
    const int act_ld = (K >> 6) * AB;
    [[maybe_unused]] const int h_ld = (geo.n_ff >> 6) * AB;
    const int nwork = tb.ts[n_expert] * nfb;
    [[maybe_unused]] const int dm_base = (!GU && base_off) ? *base_off : 0;
    const int b_lane = ((lane & 7) + 8 * (lane >> 4)) * kCodeStride + 16 * ((lane >> 3) & 1);

    auto row_ptr = [&](const uint8_t* bl, int f, int r) -> const uint8_t* {
        if constexpr (GU)
            return bl + ((r & 8) ? geo.up_off : 0) + (size_t) (128 * f + 8 * (r >> 4) + (r & 7)) * geo.gu_row;
        else
            return bl + geo.down_off + (size_t) (kOutRows * f + r) * geo.d_row;
    };
    auto prefetch_unit = [&](const uint8_t* p, int u) {
        pf_l2(p + u * C::RB);
        pf_l2(p + u * C::RB + C::RB - 1);
    };

    if (tid == 0) misc[0] = atomicAdd(ctr, 1);
    __syncthreads();
    int w = misc[0];
    while (w < nwork) {
        const int2 tl = tb.tiles[w / nfb];
        const int fb = w % nfb, e = tl.x, row0 = tl.y;
        const int nrows = min(kTileNr, tb.off[e + 1] - row0);
        const int npairs = (nrows + 15) >> 4;
        const uint8_t* blob = (const uint8_t*) blobs[e];
        int nxt = 0;
        if (tid == 0) nxt = atomicAdd(ctr, 1);
        if (tid < kTileNr) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : 0;

        uint32_t lo4_pack = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh)
                lo4_pack |= ((uint32_t) (uintptr_t) row_ptr(blob, fb, 32 * warp + 16 * i + 8 * hh + g) & (C::CG - 1u))
                            << (4 * (2 * i + hh));
        const uint8_t* myrow = row_ptr(blob, fb, tid);
        __syncthreads();

        // Callers guarantee [round_down_16(blob), round_up_16(blob + blob_bytes)) is readable;
        // aligning each cp.async down by mis stays inside that range for all rows and super-blocks.
        auto load_raw = [&](int u) {
            const int dst = C::OFF_RAW + (u & 1) * C::RAWBUF;
            auto copy_part = [&](int k) {
                const int idx = tid + k * kThreads, r = idx / C::NP, p = idx - r * C::NP;
                const uint8_t* a = row_ptr(blob, fb, r) + u * C::RB;
                const uint32_t mis = (uint32_t) (uintptr_t) a & (C::CG - 1u);
                if (p < (int) ((mis + C::RB + C::CG - 1) / C::CG)) {
                    if constexpr (C::CG == 16) cp16(smem + dst + r * C::SLOT + 16 * p, a - mis + 16 * p);
                    else cp4(smem + dst + r * C::SLOT + 4 * p, a - mis + 4 * p);
                }
            };
            if constexpr (WT == T_IQ3_S || WT == T_Q2_K) {
#pragma unroll 4
                for (int k = 0; k < kOutRows * C::NP / kThreads; ++k) copy_part(k);
            } else {
#pragma unroll
                for (int k = 0; k < kOutRows * C::NP / kThreads; ++k) copy_part(k);
            }
        };
        auto load_act = [&](int c) {
            const int so = (c & 1) * C::ACT_BYTES;
#pragma unroll
            for (int k = 0; k < kTileNr * C::ACT_PARTS / kThreads; ++k) {
                const int idx = tid + k * kThreads, r = idx / C::ACT_PARTS, p = idx - r * C::ACT_PARTS;
                if (r >= nrows) break;
                const uint8_t* s = act + (size_t) srow[r] * (size_t) act_ld + (size_t) (2 * c) * AB;
                if (p < 8) {
                    cp16(smem + so + r * kCodeStride + 16 * p, s + (p >> 2) * AB + 16 * (p & 3));
                } else {
                    cp4(smem + so + kTileNr * kCodeStride + 4 * ((p - 8) * kTileNr + r),
                        s + ((p - 8) >> 1) * AB + 64 + 4 * (p & 1));
                }
            }
        };

        load_raw(0);
        load_act(0);
        cp_commit();
#pragma unroll
        for (int u = 1; u <= kPrefetchDepth; ++u)
            if (u < nu) prefetch_unit(myrow, u);

        float acc[2][16][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

        uint32_t pr[2][2];
        // Pack {d, dmin} fp16 pairs for Q2_K to stay under the register budget without local spills.
        std::conditional_t<WT == T_Q2_K, uint32_t, float> dd[2][2];
#pragma unroll 1
        for (int c = 0; c < nc; ++c) {
            cp_wait<0>();
            __syncthreads();
            if (c + 1 < nc) {
                load_act(c + 1);
                if constexpr (C::PER_C) {
                    const int u = c + 1;
                    load_raw(u);
                    if (u + kPrefetchDepth < nu) prefetch_unit(myrow, u + kPrefetchDepth);
                } else if (((c + 1) & 1) == 0) {
                    const int u = (c + 1) >> 1;
                    load_raw(u);
                    if (u + kPrefetchDepth < nu) prefetch_unit(myrow, u + kPrefetchDepth);
                }
            }
            cp_commit();
            if (c == 1) {
                const int wn = misc[1];
                if (wn < nwork) {
                    const int2 tn = tb.tiles[wn / nfb];
                    const uint8_t* nrow = row_ptr((const uint8_t*) blobs[tn.x], wn % nfb, tid);
#pragma unroll
                    for (int u = 0; u < kPrefetchDepth; ++u)
                        if (u < nu) prefetch_unit(nrow, u);
                }
            }
            if (C::PER_C || (c & 1) == 0) {
                const int u = C::PER_C ? c : (c >> 1);
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        const uint32_t lo4 = (lo4_pack >> (4 * (2 * i + hh))) & (C::CG - 1u);
                        pr[i][hh] = C::OFF_RAW + (u & 1) * C::RAWBUF + (32 * warp + 16 * i + 8 * hh + g) * C::SLOT +
                                    ((lo4 + u * C::RB) & (C::CG - 1u));
                        if constexpr (WT == T_Q2_K) {
                            dd[i][hh] = lds32_2a(smem, pr[i][hh] + 80);
                        } else if constexpr (WT == T_MXFP4) {
                            dd[i][hh] = 1.0f;
                        } else {
                            dd[i][hh] = half_at(lds16(smem, pr[i][hh])) * dsf(WT);
                        }
                    }
            }
            const int so = (c & 1) * C::ACT_BYTES;
            auto run_subblock = [&](int j) {
                uint32_t a[2][4];
                [[maybe_unused]] float dw[2][2], nm[2][2];
                [[maybe_unused]] uint32_t scp[2][2];
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        uint32_t lo, hi, sp;
                        float d0;
                        float ds_in = 0.0f;
                        if constexpr (WT != T_Q2_K) ds_in = dd[i][hh];
                        decode_subblock<WT>(smem, pr[i][hh], 4 * (c & 1) + j, t, sgrid, ds_in, lo, hi, d0, sp);
                        a[i][hh] = lo;
                        a[i][2 + hh] = hi;
                        if constexpr (C::P16) {
                            scp[i][hh] = sp;
                        } else {
                            dw[i][hh] = d0;
                            nm[i][hh] = -MAGICF * d0;
                        }
                    }
                const float* sdx = (const float*) (smem + so + kTileNr * kCodeStride) + j * kTileNr;
#pragma unroll
                for (int np = 0; np < 8; ++np) {
                    if (np >= npairs) break;
                    uint32_t bq[4];
                    ldsm4(bq, smem + so + b_lane + np * 16 * kCodeStride + 32 * j);
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
                        const float2 dx = *(const float2*) (sdx + 16 * np + 8 * nn + 2 * t);
                        [[maybe_unused]] int sl0 = 0, sl1 = 0, sh0 = 0, sh1 = 0;
                        if constexpr (WT == T_Q2_K) {
                            int s_lo[4], s_hi[4];
                            mma16_z(s_lo, 0x01010101u, 0x01010101u, bq[2 * nn]);
                            mma16_z(s_hi, 0x01010101u, 0x01010101u, bq[2 * nn + 1]);
                            sl0 = s_lo[0];
                            sl1 = s_lo[1];
                            sh0 = s_hi[0];
                            sh1 = s_hi[1];
                        }
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            float* ac = acc[i][2 * np + nn];
                            if constexpr (C::P16) {
                                int d[4], ev[4];
                                mma16_z(d, a[i][0], a[i][1], bq[2 * nn]);
                                mma16_z(ev, a[i][2], a[i][3], bq[2 * nn + 1]);
                                if constexpr (WT == T_Q2_K) {
#pragma unroll
                                    for (int h = 0; h < 2; ++h) {
                                        const float d_val = half_at(dd[i][h]);
                                        const float dm_val = half_at(dd[i][h] >> 16);
                                        const uint32_t sp = scp[i][h];
                                        const int sc0 = (int) (sp & 15u), m0 = (int) ((sp >> 4) & 15u);
                                        const int sc1 = (int) ((sp >> 8) & 15u), m1 = (int) ((sp >> 12) & 15u);
                                        const int qt0 = d[2 * h] * sc0 + ev[2 * h] * sc1;
                                        const int mt0 = sl0 * m0 + sh0 * m1;
                                        ac[2 * h] = __fmaf_rn(__fmaf_rn((float) qt0, d_val, -(float) mt0 * dm_val),
                                                              dx.x, ac[2 * h]);
                                        const int qt1 = d[2 * h + 1] * sc0 + ev[2 * h + 1] * sc1;
                                        const int mt1 = sl1 * m0 + sh1 * m1;
                                        ac[2 * h + 1] =
                                            __fmaf_rn(__fmaf_rn((float) qt1, d_val, -(float) mt1 * dm_val), dx.y,
                                                      ac[2 * h + 1]);
                                    }
                                } else {
                                    const float dd0x = dd[i][0] * dx.x, dd0y = dd[i][0] * dx.y;
                                    const float dd1x = dd[i][1] * dx.x, dd1y = dd[i][1] * dx.y;
                                    const int s0a = (int) (scp[i][0] & 0xFFu), s0b = (int) (scp[i][0] >> 8);
                                    const int s1a = (int) (scp[i][1] & 0xFFu), s1b = (int) (scp[i][1] >> 8);
                                    ac[0] = __fmaf_rn((float) (d[0] * s0a + ev[0] * s0b), dd0x, ac[0]);
                                    ac[1] = __fmaf_rn((float) (d[1] * s0a + ev[1] * s0b), dd0y, ac[1]);
                                    ac[2] = __fmaf_rn((float) (d[2] * s1a + ev[2] * s1b), dd1x, ac[2]);
                                    ac[3] = __fmaf_rn((float) (d[3] * s1a + ev[3] * s1b), dd1y, ac[3]);
                                }
                                continue;
                            }
                            int d[4];
                            mma32(d, a[i], bq[2 * nn], bq[2 * nn + 1]);
                            ac[0] = __fmaf_rn(__fmaf_rn(__int_as_float(d[0]), dw[i][0], nm[i][0]), dx.x, ac[0]);
                            ac[1] = __fmaf_rn(__fmaf_rn(__int_as_float(d[1]), dw[i][0], nm[i][0]), dx.y, ac[1]);
                            ac[2] = __fmaf_rn(__fmaf_rn(__int_as_float(d[2]), dw[i][1], nm[i][1]), dx.x, ac[2]);
                            ac[3] = __fmaf_rn(__fmaf_rn(__int_as_float(d[3]), dw[i][1], nm[i][1]), dx.y, ac[3]);
                        }
                    }
                }
            };
            if constexpr (WT == T_Q2_K) {
#pragma unroll 1
                for (int j = 0; j < 4; ++j) run_subblock(j);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) run_subblock(j);
            }
            if (c == 0 && tid == 0) misc[1] = nxt;
        }

        if constexpr (GU) {
            float* sam = (float*) (smem + (nc & 1) * C::ACT_BYTES);
            const float lim = geo.clamp;
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    float am = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float gt = acc[i][n][cc], up = acc[i][n][2 + cc];
                        if (lim > 0.0f) {
                            gt = fminf(gt, lim);
                            up = fmaxf(fminf(up, lim), -lim);
                        }
                        const float h = (gt / (1.0f + __expf(-gt))) * up;
                        acc[i][n][cc] = h;
                        am = fmaxf(am, fabsf(h));
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    acc[0][n][2 + cc] = am;
                    if (g == 0) sam[warp * kTileNr + 8 * n + 2 * t + cc] = am;
                }
            __syncthreads();
            const int blk = 4 * fb + (warp >> 1), hh = blk & 1;
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int r = 8 * n + 2 * (int) t + cc;
                    if (r < nrows) {
                        const float am = fmaxf(acc[0][n][2 + cc], sam[(warp ^ 1) * kTileNr + r]);
                        const float inv = am >= 1e-36f ? 127.0f / am : 0.0f;
                        uint8_t* o = out + (size_t) (row0 + r) * (size_t) h_ld + (blk >> 1) * AB;
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const int qv = __float2int_rn(acc[i][n][cc] * inv);
                            o[32 * hh + 16 * (warp & 1) + 8 * i + g] = (uint8_t) (int8_t) qv;
                        }
                        if ((warp & 1) == 0 && g == 0) *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                    }
                }
        } else {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int n = 0; n < 16; ++n)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = 8 * n + 2 * (int) t + (q & 1);
                        if (r < nrows) {
                            const size_t idx = (size_t) (dm_base + row0 + r) * (size_t) geo.n_embd + kOutRows * fb +
                                               32 * warp + 16 * i + 8 * (q >> 1) + g;
                            dm_ptr[idx] = acc[i][n][q];
                        }
                    }
        }
        __syncthreads();
        w = misc[1];
    }
#else
    (void) geo;
    (void) n_expert;
    (void) blobs;
    (void) tb;
    (void) act;
    (void) src;
    (void) out;
    (void) dm_ptr;
    (void) base_off;
    (void) ctr;
#endif
}

template <int WT, bool GU>
bool setup_one_variant(int& occ_out) {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, moe_iq_kernel<WT, GU>) != cudaSuccess || fa.ptxVersion < 80) return false;
    constexpr int sm = TileCfg<WT>::SMEM;
    if (cudaFuncSetAttribute(moe_iq_kernel<WT, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) != cudaSuccess)
        return false;
    int n = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, moe_iq_kernel<WT, GU>, kThreads, sm) != cudaSuccess || n <= 0)
        return false;
    occ_out = n;
    return true;
}

template <int WT>
bool setup_iq_impl(int& occ_gu, int& occ_dn) {
    return setup_one_variant<WT, true>(occ_gu) && setup_one_variant<WT, false>(occ_dn);
}

template <int WT>
void launch_iq_impl(bool gu, unsigned grid, const Geom& g, int n_expert, const void* const* blobs, const Tables& tb,
                    const void* act, const int32_t* src, void* out, float* dm, const int32_t* base_off, int* ctr,
                    cudaStream_t s) {
    if (gu) {
        moe_iq_kernel<WT, true><<<grid, kThreads, TileCfg<WT>::SMEM, s>>>(
            g, n_expert, blobs, tb, (const uint8_t*) act, src, (uint8_t*) out, nullptr, nullptr, ctr);
    } else {
        moe_iq_kernel<WT, false><<<grid, kThreads, TileCfg<WT>::SMEM, s>>>(
            g, n_expert, blobs, tb, (const uint8_t*) act, src, nullptr, dm, base_off, ctr);
    }
}

}  // namespace basalt::prefill::iq::detail

#define BASALT_DEFINE_IQ_DOWN_FMT(name, WT)                                                                           \
    namespace basalt::prefill::iq::detail {                                                                           \
    bool setup_iq_##name(int& occ_gu, int& occ_dn) {                                                                  \
        occ_gu = 0;                                                                                                   \
        return setup_one_variant<WT, false>(occ_dn);                                                                  \
    }                                                                                                                 \
    void launch_iq_##name(bool gu, unsigned grid, const Geom& g, int n_expert, const void* const* blobs,              \
                          const Tables& tb, const void* act, const int32_t* src, void* out, float* dm,                \
                          const int32_t* base_off, int* ctr, cudaStream_t s) {                                        \
        (void) gu;                                                                                                    \
        (void) src;                                                                                                   \
        (void) out;                                                                                                   \
        moe_iq_kernel<WT, false><<<grid, kThreads, TileCfg<WT>::SMEM, s>>>(                                           \
            g, n_expert, blobs, tb, (const uint8_t*) act, nullptr, nullptr, dm, base_off, ctr);                       \
    }                                                                                                                 \
    }

#define BASALT_DEFINE_IQ_FMT(name, WT)                                                                                \
    namespace basalt::prefill::iq::detail {                                                                           \
    bool setup_iq_##name(int& occ_gu, int& occ_dn) { return setup_iq_impl<WT>(occ_gu, occ_dn); }                      \
    void launch_iq_##name(bool gu, unsigned grid, const Geom& g, int n_expert, const void* const* blobs,              \
                          const Tables& tb, const void* act, const int32_t* src, void* out, float* dm,                \
                          const int32_t* base_off, int* ctr, cudaStream_t s) {                                        \
        launch_iq_impl<WT>(gu, grid, g, n_expert, blobs, tb, act, src, out, dm, base_off, ctr, s);                    \
    }                                                                                                                 \
    }
