// src/kernels/cuda/window_gemm.cuh - the decode window products' kernel for NVFP4, BF16 and Q8 matrices (see
// include/basalt/kernels/window_gemm.hpp; FP8 runs window_gemm_sliced.cuh).  No kernel is instantiated here.
//
// A work item is RS rows of each of NM matrices over one slice of K. Each warp owns MW tiles of 16 rows.
// For SwiGLU it owns either gate or up rows, or matching tiles of both. The grid is at most one wave of blocks,
// each taking items blockIdx.x, + gridDim.x, ...: their chunks of CH values stream through shared memory in order.
// The first copies issue before the PDL wait since weights are constant. Each warp runs its rows on mma m16n8k16
// with the window's rows as the columns, NT tiles of 8. Thread (g, c) holds weight rows
// g and g + 8 of its warp and activation column g of each tile; in every 64-value block of K it takes values
// 16c .. 16c + 15 (for NVFP4 exactly one UE4M3 group per row), step s's k-slots {2c, 2c+1} values 16c + 4s, +1 and
// {2c+8, 2c+9} values 16c + 4s + 2, +3, and multiplies the same values of its activation column, so the sums are plain
// dot products.  With several slices each block writes its sums to the workspace, and the last block of a row tile to
// finish (a ticket) adds them in slice order and applies the epilogue.  The slice count depends on the call's shapes and
// the device only, never on T: a column's bits are the same at any T and any NT.
//
// Adapts the launch protocol of Infernix's decode products (Apache-2.0, by Ian Ranson and the Infernix contributors;
// see THIRD_PARTY_LICENSES): weights staged before the PDL wait, dependents started once the weights are read.
#pragma once

#include "basalt/backend/cuda/turing/turing_fp_cvt.cuh"
#include "basalt/kernels/narrow_bf16.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <type_traits>

namespace basalt::kernels::wgemm::detail {

#if defined(BASALT_TURING) || (defined(BASALT_CUDA_CC) && BASALT_CUDA_CC == 75)
inline constexpr bool kIsTuring = true;
#else
inline constexpr bool kIsTuring = false;
#endif

// a tensor map's bytes as a kernel argument (the descriptor type's own alignment is not representable on every host
// compiler: the argument carries the bytes at the boundary the hardware needs)
struct alignas(64) WMap {
    unsigned long long w[16];
};

struct Args {
    const uint8_t* w[kMaxMatrices];
    const uint8_t* sp[kMaxMatrices];   // NVFP4 scale planes
    int64_t rows[kMaxMatrices];
    const float* scale[kMaxMatrices];
    const float* row_scales[kMaxMatrices];   // F8: a scale per row, or null
    float* y[kMaxMatrices];
    uint16_t* y16[kMaxMatrices];
    int64_t ld_y[kMaxMatrices];
    int64_t row_off[kMaxMatrices];   // the matrix's first row in the workspace's rows
    int tile0[kMaxMatrices + 1];     // the matrix's first tile (tile0[n]: all tiles)
    int n;
    int64_t K, part_rows;
    int T, tiles, ks, cps, nchunks, epi;
    int groups;            // kRows-row groups of the T rows: group j is rows 64j .. 64j + 63, with its own workspace part
    const uint16_t* act;   // bf16 rows
    uint16_t* act_out;     // SwiGLU: h as the next product's bf16 rows ([16][rows]), or null
    float* partial;
    int32_t* tickets;
};

// a TM kernel's arguments: the call's, and its matrices' codes as [rows][K / 2] bytes, boxes of 128 bytes x RS rows
struct TmArgs {
    Args a;
    WMap wmap[kMaxMatrices];
};
__device__ __forceinline__ const Args& arg_of(const Args& a) { return a; }
__device__ __forceinline__ const Args& arg_of(const TmArgs& p) { return p.a; }
__device__ __forceinline__ const WMap* maps_of(const Args&) { return nullptr; }
__device__ __forceinline__ const WMap* maps_of(const TmArgs& p) { return p.wmap; }

template <int F, int RS, int NM, int CH, int ST>
struct Cfg {
    static constexpr int kThreads = 32 * NM * RS / 16;   // with one 16-row tile per warp
    static constexpr int CB = F == (int) Format::Q8 ? CH : F == (int) Format::Bf16 ? 2 * CH : CH / 2;   // weight bytes per row per chunk
    static constexpr int P = CB / 16;                                        // 16-byte pieces per row per chunk
    static constexpr int SB = F == (int) Format::Nvfp4 ? (CH / 64) * RS * 4 : F == (int) Format::Q8 ? RS * (CH / 16) : 0;   // scale bytes per matrix per chunk
    static constexpr int MB = RS * CB + SB;                                  // bytes per matrix per stage
    static constexpr int kStage = NM * MB;
    static constexpr int kSmem = ST * kStage;
    static constexpr int kScalePiece = RS / 8;                               // a scale tile line's bytes for RS rows
    static_assert(RS % 16 == 0 && CH % 64 == 0, "window gemm: tile shape");
    static_assert(F != (int) Format::Nvfp4 || (RS == 32 || RS == 64 || RS == 128), "window gemm: NVFP4 rows per block");
};

// the piece a row's 16-byte piece q lands on in shared memory (bank spread for the reads below)
template <int F, int P> __device__ __forceinline__ int swz(int r) {
    if constexpr (F == (int) Format::Q8) return P >= 8 ? (r & 1) << 2 : 0;
    else if constexpr (F == (int) Format::Bf16) return P >= 16 ? (r & 1) << 3 : 0;
    else if constexpr (P >= 8) return (r & 3) << 1;
    else if constexpr (P == 4) return ((r >> 1) & 1) << 1;
    else return 0;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
template <int N> __device__ __forceinline__ void cp_async(void* smem, const void* gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    if constexpr (N == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
    else asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(s), "l"(gmem), "n"(N));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_wait(unsigned long long* b, unsigned parity) {
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n"
                 ::"r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_expect(unsigned long long* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const WMap* map, int c0, int c1, unsigned long long* b) {
    // The activation rows feed every output tile. Give the streamed weight codes lower L2 priority.
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
                 "[%0], [%1, {%2, %3}], [%4], %5;"
                 ::"r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(b)), "l"(policy) : "memory");
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, unsigned bytes, unsigned long long* b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)) : "memory");
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void mma(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                    unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// two int8 (the low 16 bits of x, the low byte the lower half) as bf16x2, exact
__device__ __forceinline__ unsigned s8x2_bf16(unsigned x) {
    const float f0 = __int_as_float(0x4B000000 | ((x ^ 0x80u) & 0xffu)) - 8388736.0f;
    const float f1 = __int_as_float(0x4B000000 | (((x >> 8) ^ 0x80u) & 0xffu)) - 8388736.0f;
    unsigned h;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(f1), "f"(f0));
    return h;
}
__device__ __forceinline__ unsigned bf16x2_mul(unsigned a, unsigned b) {
    unsigned d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
#endif
__device__ __forceinline__ uint4 ld_nc16(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
// a thread's 32 bytes of an activation column (32-byte aligned) as two 16-byte halves: one 256-bit load where the
// architecture has it
__device__ __forceinline__ void ld_nc32(const void* p, uint4& lo, uint4& hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.nc.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w), "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(p));
#else
    lo = ld_nc16(p);
    hi = ld_nc16((const uint8_t*) p + 16);
#endif
}

// Genuine Turing (sm_75) kernel for NVFP4, BF16 and Q8 decode window products (plain and SwiGLU).
// Exact software decode via turing_fp_cvt.cuh with FP32 accumulation; zero cp.async/TMA/BF16-MMA/smem opt-in.
template <int F, int RS, int NM>
__global__ void __launch_bounds__(128) wgemm_turing_kernel(const Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    namespace bt = basalt::backend::cuda::turing;
    constexpr int kWarps = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int total_items = a.tiles * a.groups;
    const int64_t K = a.K;
    const int64_t k_blocks64 = K >> 6;

    for (int item = blockIdx.x; item < total_items; item += gridDim.x) {
        const int grp = item % a.groups, tile = item / a.groups;
        int mi = 0;
        if constexpr (NM == 1) {
            while (mi + 1 < a.n && tile >= a.tile0[mi + 1]) ++mi;
        }
        const int64_t row0 = (int64_t) (tile - a.tile0[mi]) * RS;
        const int64_t rows = a.rows[mi];
        const int c0 = grp * kRows;
        const int T = min(kRows, a.T - c0);

        for (int r_local = warp; r_local < RS; r_local += kWarps) {
            const int64_t r = row0 + r_local;
            if (r >= rows) continue;
            for (int col = 0; col < T; ++col) {
                const uint16_t* xrow = a.act + (int64_t) (c0 + col) * K;
                auto dot_matrix = [&](int mat) -> float {
                    float acc = 0.0f;
                    if constexpr (F == (int) Format::Bf16) {
                        const uint16_t* wrow = reinterpret_cast<const uint16_t*>(a.w[mat]) + r * K;
                        for (int64_t k = lane; k < K; k += 32) {
                            acc = fmaf(__bfloat162float(__ushort_as_bfloat16(wrow[k])),
                                       __bfloat162float(__ushort_as_bfloat16(xrow[k])), acc);
                        }
                    } else if constexpr (F == (int) Format::Q8) {
                        const int8_t* wrow = reinterpret_cast<const int8_t*>(a.w[mat]) + r * K;
                        const __half* srow = reinterpret_cast<const __half*>(a.sp[mat]) + r * (K >> 5);
                        for (int64_t k = lane; k < K; k += 32) {
                            const float sc = __half2float(srow[k >> 5]);
                            acc = fmaf((float) wrow[k] * sc,
                                       __bfloat162float(__ushort_as_bfloat16(xrow[k])), acc);
                        }
                    } else {
                        const uint8_t* wrow = a.w[mat] + r * (K >> 1);
                        const uint8_t* sp_tile_base = a.sp[mat] + (r >> 7) * k_blocks64 * 512 +
                                                      ((r & 31) << 4) + (((r >> 5) & 3) << 2);
                        for (int64_t k = lane; k < K; k += 32) {
                            const uint8_t cb = wrow[k >> 1];
                            const uint8_t nib = (k & 1) ? (uint8_t) (cb >> 4) : (uint8_t) (cb & 0x0Fu);
                            const uint8_t sb = sp_tile_base[((k >> 6) << 9) + ((k >> 4) & 3)];
                            const float wv = __half2float(__ushort_as_half(bt::e2m1_to_f16_bits(nib))) *
                                             __half2float(__ushort_as_half(bt::e4m3_to_f16_bits(sb)));
                            acc = fmaf(wv, __bfloat162float(__ushort_as_bfloat16(xrow[k])), acc);
                        }
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
                    return acc;
                };

                if constexpr (NM == 2) {
                    const float sg = a.scale[0] ? *a.scale[0] : 1.0f;
                    const float su = a.scale[1] ? *a.scale[1] : 1.0f;
                    const float gv = dot_matrix(0) * sg;
                    const float uv = dot_matrix(1) * su;
                    if (lane == 0) {
                        const float hv = gv / (1.0f + expf(-gv)) * uv;
                        const int64_t cg = c0 + col;
                        if (a.y[0]) a.y[0][cg * a.ld_y[0] + r] = hv;
                        if (a.act_out) a.act_out[cg * rows + r] = __bfloat16_as_ushort(__float2bfloat16_rn(hv));
                    }
                } else {
                    const float sum = dot_matrix(mi);
                    if (lane == 0) {
                        const float sc = a.scale[mi] ? *a.scale[mi] : 1.0f;
                        const int64_t cg = c0 + col;
                        const int64_t ld = a.ld_y[mi];
                        if (a.epi == (int) Epilogue::AddBf16) {
                            uint16_t* d16 = a.y16[mi] + cg * ld + r;
                            *d16 = __bfloat16_as_ushort(__float2bfloat16_rn(
                                __fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(sum, sc))));
                        } else {
                            float* dst = a.y[mi] + cg * ld + r;
                            if (a.epi == (int) Epilogue::Add) *dst = __fadd_rn(*dst, __fmul_rn(sum, sc));
                            else *dst = sum * sc;
                        }
                    }
                }
            }
        }
    }
#endif
}

// CS: warps a row tile's columns are split over (each warp NT tiles of the call's CS NT): more warps an item for wide
// windows, every column's sums still made by one warp in the same order
// TM (NVFP4): one thread stages a chunk's codes with one tensor copy (TmArgs::wmap, 128-byte swizzle) and its scale lines
// with one bulk copy, completing on the stage's mbarrier: at these widths the card's power sets the speed, and a few
// large copies cost far less of it than every thread's 16-byte copies (each its own L2 access)
// (TM: the maps must stay in the parameter space, as the tensor copies read them: a grid constant)
template <int F, int RS, int NM, int CH, int ST, int NT, int MW, int CS = 1, bool TM = false>
__global__ void __launch_bounds__(Cfg<F, RS, NM, CH, ST>::kThreads * CS / MW, 1)
    wgemm_kernel(const __grid_constant__ std::conditional_t<TM, TmArgs, Args> p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    const Args& a = arg_of(p);
    const WMap* const wmap = maps_of(p);
    using C = Cfg<F, RS, NM, CH, ST>;
    constexpr bool kBf16 = F == (int) Format::Bf16, kQ8 = F == (int) Format::Q8;
    constexpr int KB = CH / 64;                       // 64-value blocks per chunk
    static_assert(!TM || (F == (int) Format::Nvfp4 && RS % 32 == 0 && RS <= 128), "window gemm: tensor-copied stages");
    constexpr int MBP = RS * C::CB + (TM ? KB * 512 : C::SB);   // a matrix's bytes in a stage (TM: whole 128-row scale lines)
    // One warp owns matching gate and up rows in a 128-row SwiGLU tile. Each activation load
    // feeds both products, and their results meet in registers.
    constexpr bool kPair = TM && NM == 2 && RS == 128;
    static_assert(!kPair || MW % 2 == 0, "paired SwiGLU warps need as many gate tiles as up tiles");
    // A paired chunk uses the usual storage for both matrices, with an independent barrier for each
    // half. The even stages hold gate rows, the odd ones up rows. A full turn still covers ST chunks.
    constexpr int kTiles = kPair ? MW / 2 : MW;
    constexpr int kCopies = kPair ? 1 : NM;
    constexpr int kStages = kPair ? 2 * ST : ST;
    constexpr int kStage = kCopies * MBP;
    __shared__ unsigned long long full[TM ? kStages : 1];   // TM: a stage's copies have landed
    constexpr int kWarpsPerM = RS / (16 * MW);        // warps per matrix
    constexpr int kThreads = 32 * NM * kWarpsPerM * CS;
    extern __shared__ __align__(16) uint8_t smem_raw[];
    // TM: the tensor copies' 128-byte swizzle needs stages on 1024-byte boundaries (the allowance has room for the shift)
    // (an offset from smem_raw, not a rounded integer cast back: the reads stay shared loads, not generic ones)
    uint8_t* const smem = TM ? smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u) : smem_raw;
    __shared__ int last;
    __shared__ float xchg[NM == 2 && !kPair ? RS * kRows : 1];   // SwiGLU: the up rows for the gate warps
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    // an item of the grid is (row tile, K slice, row group), the group fastest: the blocks that run together read the
    // same weights, so a call of several groups reads each weight tile once from memory
    const int ks = a.ks, groups = a.groups, items = a.tiles * ks * groups, G = gridDim.x;
    const int64_t row_bytes = kQ8 ? a.K : kBf16 ? 2 * a.K : a.K / 2;

    // a work item is (row tile, K slice); a block takes items blockIdx.x, + G, ... and streams their chunks as one
    // sequence through the stages
    auto matrix_of = [&](int tile) {
        int mi = 0;
        if constexpr (NM == 1)
            while (mi + 1 < a.n && tile >= a.tile0[mi + 1]) ++mi;
        return mi;
    };
    auto chunks_of = [&](int item) { return min(a.cps, a.nchunks - ((item / groups) % ks) * a.cps); };
    // The tensor copy thread can reuse the same matrix and row through a slice. In the cooperative
    // copies, compute the addresses at the point of use to keep the per-thread register count down.
    struct Slice {
        int mat;
        int64_t row;
        int k0;
    };
    auto locate = [&](int item) {
        const int unit = item / groups, tile = unit / ks, mi = matrix_of(tile);
        return Slice{mi, (int64_t) (tile - a.tile0[mi]) * RS, (unit % ks) * a.cps};
    };
    Slice slice{};
    auto issue = [&](int item, int i, int stage) {
        const Slice pos = TM ? slice : locate(item);
        const int mi = pos.mat;
        const int64_t row0 = pos.row, kc = pos.k0 + i;
        uint8_t* st = smem + stage * kStage;
        if constexpr (TM) {
            if (threadIdx.x == 0) {
                mbar_expect(&full[stage], kStage);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the stage's earlier reads before the copies
#pragma unroll
                for (int m = 0; m < kCopies; ++m) {
                    const int mat = kPair ? (stage & 1) : NM == 1 ? mi : m;
                    uint8_t* sm = st + m * MBP;
                    // (constant indices: the maps stay in the parameter space, as the copy needs)
                    const WMap* map = mat == 0 ? wmap : mat == 1 ? wmap + 1 : wmap + 2;
                    tma_2d(sm, map, (int) (kc * C::CB), (int) row0, &full[stage]);
                    bulk_copy(sm + RS * C::CB, a.sp[mat] + ((row0 >> 7) * (a.K / 64) + kc * KB) * 512, KB * 512, &full[stage]);
                }
            }
        } else {
#pragma unroll
            for (int m = 0; m < NM; ++m) {
                const int mat = NM == 1 ? mi : m;
                const uint8_t* W = a.w[mat];
                const int64_t rows = a.rows[mat];
                uint8_t* sm = st + m * C::MB;
                for (int p = threadIdx.x; p < RS * C::P; p += kThreads) {
                    const int r = p / C::P, q = p - r * C::P;
                    const int64_t row = min(row0 + r, rows - 1);   // rows past the last read the last (not written)
                    cp_async<16>(sm + r * C::CB + ((q ^ swz<F, C::P>(r)) << 4), W + row * row_bytes + kc * C::CB + q * 16);
                }
                if constexpr (kQ8) {   // each row's CH / 32 fp16 scales of the chunk
                    const uint8_t* S = a.sp[mat];
                    for (int r = threadIdx.x; r < RS; r += kThreads) {
                        const int64_t row = min(row0 + r, rows - 1);
                        cp_async<CH / 16>(sm + RS * C::CB + r * (CH / 16), S + row * (a.K / 16) + kc * (CH / 16));
                    }
                }
                if constexpr (F == (int) Format::Nvfp4) {
                    const uint8_t* S = a.sp[mat];
                    const int64_t tbase = (row0 >> 7) * (a.K / 64);
                    const int quart = (int) ((row0 & 127) >> 5) * 4;
                    for (int p = threadIdx.x; p < KB * 32; p += kThreads) {
                        const int kb = p >> 5, l = p & 31;
                        cp_async<C::kScalePiece>(sm + RS * C::CB + kb * RS * 4 + l * C::kScalePiece,
                                                 S + (tbase + kc * KB + kb) * 512 + l * 16 + quart);
                    }
                }
            }
        }
    };
    int iss_item = blockIdx.x, iss_c = 0, iss_q = 0;
    int iss_n = iss_item < items ? chunks_of(iss_item) : 0;
    if (TM && iss_item < items) slice = locate(iss_item);
    auto issue_next = [&]() {
        if (iss_item < items) {
            issue(iss_item, iss_c, iss_q % kStages);
            ++iss_q;
            if ((!kPair || (iss_q & 1) == 0) && ++iss_c == iss_n) {
                iss_c = 0;
                iss_item += G;
                if (iss_item < items) {
                    iss_n = chunks_of(iss_item);
                    if constexpr (TM) slice = locate(iss_item);
                }
            }
        }
        if constexpr (!TM) cp_commit();
    };
    if constexpr (TM) {
        if (threadIdx.x == 0) {
#pragma unroll
            for (int j = 0; j < kStages; ++j) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(&full[j])) : "memory");
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < kStages - 1; ++i) issue_next();
    pdl_wait();   // the activations and the workspace come from the kernels before this one
    // the next kernel may take SM room as blocks finish and stage its weights meanwhile; only after the wait, since a
    // dependent may read what the kernel before this one wrote before its own wait
    pdl_launch_dependents();

    const int wl = warp % (NM * kWarpsPerM), ct0 = (warp / (NM * kWarpsPerM)) * NT * 8;   // ct0: the warp's first column
    const int wm = NM == 1 || kPair ? 0 : wl / kWarpsPerM;   // this warp's matrix slot in the stage
    const int rw = kPair ? wl : wl % kWarpsPerM;
    const auto tile_row = [&](int mt) { return (rw * kTiles + mt % kTiles) * 16 + g; };
    int q = 0;   // chunks consumed
    for (int item = blockIdx.x; item < items; item += G) {
        const int grp = item % groups, wi = item / groups;
        const int tile = wi / ks, slice = wi % ks, mi = matrix_of(tile);
        const int T = min(kRows, a.T - grp * kRows), c0 = grp * kRows;   // the group's rows and its first row
        bool live[NT];
        const uint16_t* xcol[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            live[t] = ct0 + t * 8 + g < T;
            xcol[t] = a.act + (int64_t) (c0 + ct0 + t * 8 + g) * a.K + 16 * c;
        }
        const int64_t row0 = (int64_t) (tile - a.tile0[mi]) * RS;
        const int n = chunks_of(item);
        const int64_t k0 = (int64_t) slice * a.cps * CH;
        float acc[MW][NT][4];
#pragma unroll
        for (int mt = 0; mt < MW; ++mt)
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[mt][t][0] = acc[mt][t][1] = acc[mt][t][2] = acc[mt][t][3] = 0.0f;

        // Narrow windows can hold the current and next activations. At NT == 3 and 4 the tensor-copy
        // kernels recycle each slice as it is consumed, keeping just one chunk live.
        constexpr bool kAhead = NT <= 2;
        constexpr bool kSlide = TM && (NT == 3 || NT == 4);
        constexpr int kHoldB = NT <= 4 ? KB : 1;
        uint4 na[kHoldB][NT], nb[kHoldB][NT];
        auto load_x = [&](int i) {
#pragma unroll
            for (int b = 0; b < kHoldB; ++b)
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    na[b][t] = nb[b][t] = make_uint4(0, 0, 0, 0);
                    if (live[t]) ld_nc32(xcol[t] + k0 + i * CH + b * 64, na[b][t], nb[b][t]);
                }
        };
        if constexpr (kAhead || kSlide) load_x(0);
        for (int i = 0; i < n; ++i, ++q) {
            issue_next();
            if constexpr (!kAhead && !kSlide && NT <= 4) load_x(i);
            uint4 xa[kHoldB][NT], xb[kHoldB][NT];
            if constexpr (NT <= 4) {
#pragma unroll
                for (int b = 0; b < kHoldB; ++b)
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        xa[b][t] = na[b][t];
                        xb[b][t] = nb[b][t];
                    }
            }
            if (!kPair && kAhead && i + 1 < n) load_x(i + 1);
            const int first = (q % ST) * (kPair ? 2 : 1);
            if constexpr (TM) mbar_wait(&full[first], (unsigned) (q / ST) & 1u);
            else {
                cp_wait<ST - 1>();
                __syncthreads();
            }
            const uint8_t* stage = smem + first * kStage;
#pragma unroll
            for (int mt = 0; mt < MW; ++mt) {
                // Release the gate stage before starting the up tiles, so a new gate can load meanwhile.
                if (kPair && mt == kTiles) {
                    __syncthreads();
                    issue_next();
                    // Overlap the next activation load with the up tiles after releasing the gate.
                    if (kAhead && i + 1 < n) load_x(i + 1);
                    mbar_wait(&full[first + 1], (unsigned) (q / ST) & 1u);
                }
                const uint8_t* sm = stage + (kPair ? mt / kTiles : wm) * MBP;
                const int r0l = tile_row(mt), r1l = r0l + 8;
                const uint8_t* q0 = sm + r0l * C::CB;
                const uint8_t* q1 = sm + r1l * C::CB;
#pragma unroll
                for (int b = 0; b < KB; ++b) {
                    unsigned a0[4], a1[4], a2[4], a3[4];   // step s: rows g, g + 8 at k-slots 2c.., then 2c + 8..
                    if constexpr (kBf16) {   // values 16c .. 16c + 15 as eight bf16 pairs, two 16-byte pieces
                        const int pc = 8 * b + 2 * c;
                        const uint4 p0 = *(const uint4*) (q0 + ((pc ^ swz<F, C::P>(r0l)) << 4));
                        const uint4 p1 = *(const uint4*) (q0 + (((pc + 1) ^ swz<F, C::P>(r0l)) << 4));
                        const uint4 p2 = *(const uint4*) (q1 + ((pc ^ swz<F, C::P>(r1l)) << 4));
                        const uint4 p3 = *(const uint4*) (q1 + (((pc + 1) ^ swz<F, C::P>(r1l)) << 4));
                        const unsigned w0[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
                        const unsigned w1[8] = {p2.x, p2.y, p2.z, p2.w, p3.x, p3.y, p3.z, p3.w};
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            a0[s] = w0[2 * s];
                            a1[s] = w1[2 * s];
                            a2[s] = w0[2 * s + 1];
                            a3[s] = w1[2 * s + 1];
                        }
                    } else if constexpr (kQ8) {   // values 16c .. 16c + 15: half of 32-value block 2b + c / 2
                        const int pc = 4 * b + c;
                        const uint4 w0 = *(const uint4*) (q0 + ((pc ^ swz<F, C::P>(r0l)) << 4));
                        const uint4 w1 = *(const uint4*) (q1 + ((pc ^ swz<F, C::P>(r1l)) << 4));
                        const __half* ss = (const __half*) (sm + RS * C::CB);
                        const int jb = 2 * b + (c >> 1);
                        const unsigned short s0 = __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(ss[r0l * (CH / 32) + jb])));
                        const unsigned short s1 = __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(ss[r1l * (CH / 32) + jb])));
                        const unsigned sc0 = s0 | ((unsigned) s0 << 16), sc1 = s1 | ((unsigned) s1 << 16);
                        const unsigned u0[4] = {w0.x, w0.y, w0.z, w0.w}, u1[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            a0[s] = bf16x2_mul(s8x2_bf16(u0[s]), sc0);
                            a1[s] = bf16x2_mul(s8x2_bf16(u1[s]), sc1);
                            a2[s] = bf16x2_mul(s8x2_bf16(u0[s] >> 16), sc0);
                            a3[s] = bf16x2_mul(s8x2_bf16(u1[s] >> 16), sc1);
                        }
                    } else {
                        const int pc = 2 * b + (c >> 1), half = (c & 1) * 8;
                        // TM: the tensor map's 128-byte swizzle (piece j of row r at j ^ (r & 7))
                        const uint2 w0 = *(const uint2*) (q0 + ((pc ^ (TM ? r0l & 7 : swz<F, C::P>(r0l))) << 4) + half);
                        const uint2 w1 = *(const uint2*) (q1 + ((pc ^ (TM ? r1l & 7 : swz<F, C::P>(r1l))) << 4) + half);
                        unsigned s0, s1;
                        if constexpr (TM) {   // the 128-row line: row r's group c at (r & 31) * 16 + (r >> 5) * 4 + c
                            const uint8_t* ss = sm + RS * C::CB + b * 512;
                            const int g0 = (int) (row0 & 127) + r0l, g1 = g0 + 8;
                            s0 = ss[(g0 & 31) * 16 + (g0 >> 5) * 4 + c];
                            s1 = ss[(g1 & 31) * 16 + (g1 >> 5) * 4 + c];
                        } else {
                            const uint8_t* ss = sm + RS * C::CB + b * RS * 4;
                            s0 = ss[(r0l & 31) * C::kScalePiece + (r0l >> 5) * 4 + c];
                            s1 = ss[(r1l & 31) * C::kScalePiece + (r1l >> 5) * 4 + c];
                        }
                        const unsigned sc0 = e4m3x2_bf16x2(s0 | (s0 << 8)), sc1 = e4m3x2_bf16x2(s1 | (s1 << 8));
                        unsigned h0[8], h1[8];
                        e2m1x8_bf16x2_scaled(w0.x, sc0, *reinterpret_cast<unsigned(*)[4]>(h0));
                        e2m1x8_bf16x2_scaled(w0.y, sc0, *reinterpret_cast<unsigned(*)[4]>(h0 + 4));
                        e2m1x8_bf16x2_scaled(w1.x, sc1, *reinterpret_cast<unsigned(*)[4]>(h1));
                        e2m1x8_bf16x2_scaled(w1.y, sc1, *reinterpret_cast<unsigned(*)[4]>(h1 + 4));
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            a0[s] = h0[2 * s];
                            a1[s] = h1[2 * s];
                            a2[s] = h0[2 * s + 1];
                            a3[s] = h1[2 * s + 1];
                        }
                    }
                    if constexpr (NT > 4) {
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            xa[0][t] = xb[0][t] = make_uint4(0, 0, 0, 0);
                            if (live[t]) ld_nc32(xcol[t] + k0 + i * CH + b * 64, xa[0][t], xb[0][t]);
                        }
                    }
                    const int bi = NT <= 4 ? b : 0;
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const unsigned xw[8] = {xa[bi][t].x, xa[bi][t].y, xa[bi][t].z, xa[bi][t].w,
                                                xb[bi][t].x, xb[bi][t].y, xb[bi][t].z, xb[bi][t].w};
#pragma unroll
                        for (int s = 0; s < 4; ++s) mma(acc[mt][t], a0[s], a1[s], a2[s], a3[s], xw[2 * s], xw[2 * s + 1]);
                    }
                    // A wide window keeps one chunk in registers. Refill a slice after its last tile.
                    if (kSlide && mt + 1 == MW && i + 1 < n) {
#pragma unroll
                        for (int t = 0; t < NT; ++t)
                            if (live[t]) ld_nc32(xcol[t] + k0 + (i + 1) * CH + b * 64, na[b][t], nb[b][t]);
                    }
                }
            }
            __syncthreads();
        }
        // (dependents were started at the top: see the trigger before the wait)

        // ---- the item's epilogue: its slice's sums to the workspace, the last slice of the tile adds them in order
        const int mat = NM == 1 ? mi : wm;
        // gemm requires NVFP4 matrices to have whole 128-row lines. Every tensor copy fills the tile.
        const int64_t rows = a.rows[mat];
        bool final_block = true;
        if (ks > 1) {
            float* const gpart = a.partial + (int64_t) grp * ks * kRows * a.part_rows;
            int32_t* const gtick = a.tickets + (int64_t) grp * a.tiles;
            // A tensor copy fills a whole row tile. Store every 16 x 8 fragment, including
            // its padding columns, as four contiguous runs of one float per lane.
            constexpr int width = NT * CS * 8;
            const auto fragment = [&](int mt, int t, int j) {
                const int64_t row = row0 + tile_row(mt) - g + (kPair && mt >= kTiles ? rows : 0);
                return row * width + (ct0 + t * 8) * 16 + j * 32 + lane;
            };
            float* part = gpart + (int64_t) slice * kRows * a.part_rows + a.row_off[mat] * (TM ? width : 1);
#pragma unroll
            for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                for (int t = 0; t < NT; ++t)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if constexpr (TM) {
                            part[fragment(mt, t, j)] = acc[mt][t][j];
                        } else {
                            const int col = ct0 + t * 8 + 2 * c + (j & 1);
                            const int64_t r = row0 + tile_row(mt) + 8 * (j >> 1);
                            if (col < T && r < rows)
                                part[col * a.part_rows + r] = acc[mt][t][j];
                        }
                    }
            // The first barrier hands the slice to the ticket writer. Device-scope release publishes it,
            // and the last ticket acquires every preceding slice before the second barrier.
            __syncthreads();
            if (threadIdx.x == 0)
                last = __nv_atomic_fetch_add(gtick + tile, 1, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE) == ks - 1;
            __syncthreads();
            final_block = last;
            if (final_block) {
                const float* base = gpart + a.row_off[mat] * (TM ? width : 1);
                // slice by slice, every element's load of a slice issued together (each element still sums its
                // slices in order from 0)
#pragma unroll
                for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                    for (int t = 0; t < NT; ++t)
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc[mt][t][j] = 0.0f;
                for (int k = 0; k < ks; ++k) {
                    const float* bk = base + (int64_t) k * kRows * a.part_rows;
#pragma unroll
                    for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                        for (int t = 0; t < NT; ++t)
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if constexpr (TM) {
                                    acc[mt][t][j] += __ldcg(bk + fragment(mt, t, j));
                                } else {
                                    const int col = ct0 + t * 8 + 2 * c + (j & 1);
                                    const int64_t r = row0 + tile_row(mt) + 8 * (j >> 1);
                                    if (col < T && r < rows)
                                        acc[mt][t][j] += __ldcg(bk + (int64_t) col * a.part_rows + r);
                                }
                            }
                }
                if (threadIdx.x == 0) gtick[tile] = 0;
            }
        }
        if (!final_block) continue;
        if constexpr (NM == 2) {
            // Separate up warps hand off through xchg. Paired warps already have both accumulators.
            const float su = a.scale[1] ? *a.scale[1] : 1.0f, sg = a.scale[0] ? *a.scale[0] : 1.0f;
            if (!kPair && wm == 1)
#pragma unroll
                for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                    for (int t = 0; t < NT; ++t)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int col = ct0 + t * 8 + 2 * c + (j & 1);
                            const int rl = tile_row(mt) + 8 * (j >> 1);
                            if (col < T) xchg[rl * kRows + col] = acc[mt][t][j] * su;
                        }
            if constexpr (!kPair) __syncthreads();
            if (wm == 0)
#pragma unroll
                for (int mt = 0; mt < kTiles; ++mt)
#pragma unroll
                    for (int t = 0; t < NT; ++t)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int col = ct0 + t * 8 + 2 * c + (j & 1);
                            const int rl = tile_row(mt) + 8 * (j >> 1);
                            if (col >= T || (!TM && row0 + rl >= rows)) continue;
                            const float gv = acc[mt][t][j] * sg;
                            const float uv = kPair ? acc[mt + kTiles][t][j] * su : xchg[rl * kRows + col];
                            const float hv = gv / (1.0f + expf(-gv)) * uv;
                            const int64_t cg = c0 + col;
                            if (a.y[0]) a.y[0][cg * a.ld_y[0] + row0 + rl] = hv;
                            if (a.act_out) a.act_out[cg * rows + row0 + rl] = __bfloat16_as_ushort(__float2bfloat16_rn(hv));
                        }
            if constexpr (!kPair) __syncthreads();   // xchg is free for the next item
        } else {
            const float sc = a.scale[mat] ? *a.scale[mat] : 1.0f;
            float* y = a.y[mat];
            const int64_t ld = a.ld_y[mat];
            // Choose the output operation once for a tensor-copy tile. The cooperative kernels use fewer
            // registers in wide windows when the operation stays in the loop.
            auto write = [&](int epi) {
#pragma unroll
                for (int mt = 0; mt < MW; ++mt)
#pragma unroll
                    for (int t = 0; t < NT; ++t)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int col = ct0 + t * 8 + 2 * c + (j & 1);
                            const int64_t r = row0 + tile_row(mt) + 8 * (j >> 1);
                            if (col >= T || (!TM && r >= rows)) continue;
                            const float v = acc[mt][t][j] * sc;
                            const int64_t cg = c0 + col;
                            if (epi == (int) Epilogue::AddBf16) {
                                uint16_t* d16 = a.y16[mat] + cg * ld + r;
                                // the product rounded as Store leaves it (no fma into the add), then one add, one rounding
                                *d16 = __bfloat16_as_ushort(__float2bfloat16_rn(
                                    __fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(acc[mt][t][j], sc))));
                                continue;
                            }
                            float* dst = y + cg * ld + r;
                            // Add, pinned as the compiler contracted it: one tile of columns rounds the product, then
                            // adds; wider tiles fuse the two (a row's bits differ between the widths)
                            if (epi == (int) Epilogue::Add)
                                *dst = NT == 1 ? __fadd_rn(*dst, __fmul_rn(acc[mt][t][j], sc)) : __fmaf_rn(acc[mt][t][j], sc, *dst);
                            else *dst = v;
                        }
            };
            if constexpr (!TM) {
                write(a.epi);
            } else if (a.epi == (int) Epilogue::AddBf16) {
                write((int) Epilogue::AddBf16);
            } else if (a.epi == (int) Epilogue::Add) {
                write((int) Epilogue::Add);
            } else {
                write((int) Epilogue::Store);
            }
        }
    }
    cp_wait<0>();
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

/// A kernel instantiation as the host dispatch sees it.
struct Kernel {
    void (*fn)(Args) = nullptr;
    void (*fn_tm)(TmArgs) = nullptr;   // or its weights come through tensor maps (TmArgs::wmap)
    int threads = 0, smem = 0, rs = 0, ch = 0, nm = 1;
    const void* entry() const { return fn_tm ? (const void*) fn_tm : (const void*) fn; }
};

}  // namespace basalt::kernels::wgemm::detail
