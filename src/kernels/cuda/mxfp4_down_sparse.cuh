// src/kernels/cuda/mxfp4_down_sparse.cuh - a gateless expert's MXFP4 W_down over the column-major layout
// (kernels::cpu::mxfp4_permute_down_colmajor), reading only the columns some entry's squared-ReLU value needs.
//
// The layout: groups of 32 columns, each n_embd * 17 bytes - the n_embd rows' E8M0 scales of the group's block, then its
// 32 columns of n_embd / 2 bytes; in column j, byte ch * 32 + k holds row ch * 64 + k's E2M1 code (low nibble) and row
// ch * 64 + 32 + k's (high). Most of a ReLU2 row's q8_1 codes are exact zeros, and relu2_q8_1_entries_kernel writes a
// word a (entry, group) whose bit c says code c is not: a column whose bit no entry of a pass has set is never read.
//
// A block owns 64 * CH output rows (CH bytes a lane of every column it reads: a warp reads 32 * CH contiguous bytes)
// and one expert at a time; its eight warps split the groups into contiguous ranges. A warp turns its groups' masks
// into a list of (group, column) items, resolves 32 at a time (a lane an item) and issues all their column loads
// before it multiplies, so a warp keeps up to 32 loads in flight across group boundaries. The products are integers per
// (row, group) - the doubled E2M1 values times the q8_1 codes, exact - then (scale * d) * sum in FP32 as
// mxfp4_apply_q8_half does, summed per warp in group order and across the warps in a fixed order through shared memory:
// no atomics, the same bits every run, and an entry's rows do not depend on the entries beside it (a group or column it
// does not use adds an exact zero). Versus the row-major kernels the sums differ only in their FP32 order.
#pragma once

#include "iq_kernels_quant.cuh"
#include "mxfp4_cpasync.cuh"

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/mxfp4_scale.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr int kSpWarps = 8;       // eight warps, three blocks an SM (64 registers)
constexpr int kSpMinBlocks = 3;
constexpr int kSpQ8 = 36;         // sizeof(block_q8_1): ds (half2), then 32 codes
constexpr int kSpMaxRows = 256;   // the most grid rows (entries walked side by side) a call launches

// Shared memory of a block of 64 * ch rows at n_groups groups: the entry's q8_1 row (then, once every warp has read it,
// the eight warps' partial rows in its place), and the rows' scales of every group.
__host__ __device__ constexpr size_t sp_align16(size_t v) { return (v + 15) & ~(size_t) 15; }
__host__ __device__ constexpr size_t sp_q_bytes(int ng) { return sp_align16((size_t) ng * kSpQ8); }
__host__ __device__ constexpr size_t sp_red_bytes(int ch) { return (size_t) kSpWarps * 64 * ch * sizeof(float); }
__host__ __device__ constexpr size_t sp_a_bytes(int ng, int ch) {
    return sp_q_bytes(ng) > sp_red_bytes(ch) ? sp_q_bytes(ng) : sp_red_bytes(ch);
}
__host__ __device__ constexpr size_t sp_sc_bytes(int ng, int ch) { return sp_align16((size_t) ng * 64 * ch); }
__host__ __device__ constexpr size_t sp_smem_bytes(int ng, int ch) { return sp_a_bytes(ng, ch) + sp_sc_bytes(ng, ch); }

__device__ __forceinline__ void sp_cp_async_4(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800   // a Turing peer: a plain copy (the __syncthreads after the copies orders it)
    *static_cast<uint32_t*>(smem_ptr) = *static_cast<const uint32_t*>(glob_ptr);
#else
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(a), "l"(glob_ptr));
#endif
}

template<int CH>
__device__ __forceinline__ uint32_t sp_load_col(const uint8_t* p) {
    if constexpr (CH == 1) return (uint32_t) __ldg(p);
    else if constexpr (CH == 2) return (uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p));
    else return __ldg(reinterpret_cast<const uint32_t*>(p));
}

// A lane's 2 * CH rows in the order its codes decode (sp_decode): value b is row lo + 2 (b / 4) + (b % 4) / 2, plus 32
// for odd b (byte j of the lane's slice of a column holds row lo + j's code low and row lo + 32 + j's high).
__device__ __forceinline__ int sp_row(int b, int lo) { return lo + 2 * (b >> 2) + ((b & 3) >> 1) + 32 * (b & 1); }

// The doubled E2M1 values of a lane's CH bytes as int8 lanes, four a word in sp_row order: kvalues_mxfp4 picked by
// byte_perm from a table held in the instruction (the low 3 bits of a nibble pick from the magnitudes, bit 3 the sign).
template<int CH>
__device__ __forceinline__ void sp_decode(uint32_t w, uint32_t (&cw)[CH > 1 ? CH / 2 : 1]) {
    constexpr uint32_t t0 = 0x03020100u, t1 = 0x0C080604u, t2 = 0xFDFEFF00u, t3 = 0xF4F8FAFCu;
#pragma unroll
    for (int h = 0; h < (CH > 1 ? CH / 2 : 1); ++h) {
        const uint32_t x = (w >> (16 * h)) & 0xFFFFu;   // four nibbles: byte 2h low, high, byte 2h + 1 low, high
        const uint32_t pos = __byte_perm(t0, t1, x), neg = __byte_perm(t2, t3, x);
        cw[h] = __byte_perm(pos, neg, 0x3210u | ((x & 0x8888u) >> 1));
    }
}

// One entry's rows [r0, r0 + 64 * CH) of the expert whose down matrix starts at `wd`, a warp over its groups [cw0,
// cw1): the entry's q8_1 row is in sq, the rows' scales in ssc ([ng][64 * CH]). A window of 32 groups lists its items
// (the columns whose code is not zero) group by group, each group's padded to a multiple of 4 with items of code 0, so
// four items in a row share a group: their decoded columns transpose into a word a row and one dp4a a row takes all
// four codes. acc: the warp's partial sums of the lane's rows (sp_row order).
template<int CH>
__device__ __forceinline__ void sp_entry(const uint8_t* __restrict__ wd, int n_embd, int ng, int r0,
                                         const uint32_t* __restrict__ mask_row, const uint8_t* __restrict__ sq,
                                         const uint8_t* __restrict__ ssc, int cw0, int cw1, int lane,
                                         float (&acc)[2 * CH]) {
    constexpr int R = 2 * CH, ROWS = 64 * CH, NW = CH > 1 ? CH / 2 : 1;
    const uint32_t gbytes = (uint32_t) n_embd * 17u, col_stride = (uint32_t) (n_embd >> 1);
    const uint8_t* colbase = wd + n_embd + (r0 >> 1) + lane * CH;
    const int lo = ((lane * CH) >> 5) * 64 + ((lane * CH) & 31);
#pragma unroll
    for (int b = 0; b < R; ++b) acc[b] = 0.0f;
    for (int wb = cw0; wb < cw1; wb += 32) {
        const uint32_t m = wb + lane < cw1 ? __ldg(mask_row + wb + lane) : 0u;
        const int pc = (__popc(m) + 3) & ~3;   // the group's items, padded
        int P = pc;                            // inclusive prefix over the window's groups
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, P, o);
            if (lane >= o) P += v;
        }
        const int T = __shfl_sync(0xffffffffu, P, 31);
        int cur = -1;   // the window's group whose integer sums are open
        int isum[R];
#pragma unroll
        for (int b = 0; b < R; ++b) isum[b] = 0;
        auto flush = [&]() {
            const int cg = wb + cur;
            const float d = __low2float(*reinterpret_cast<const half2*>(sq + cg * kSpQ8));
#pragma unroll
            for (int b = 0; b < R; ++b) {
                acc[b] += (mxfp4_scale(ssc[cg * ROWS + sp_row(b, lo)]) * d) * (float) isum[b];
                isum[b] = 0;
            }
        };
        for (int base = 0; base < T; base += 32) {
            // lane j resolves item base + j: its group (the first lane whose prefix passes it) and column, or padding
            const int t = base + lane;
            int k = 0;
#pragma unroll
            for (int s = 16; s >= 1; s >>= 1) {
                const int pp = __shfl_sync(0xffffffffu, P, k + s - 1);
                if (pp <= t) k += s;
            }
            const uint32_t mk = __shfl_sync(0xffffffffu, m, k);
            int r = t - (__shfl_sync(0xffffffffu, P, k) - __shfl_sync(0xffffffffu, pc, k));
            const bool real = t < T && r < __popc(mk);
            int c = 0;
            uint32_t x = mk;
#pragma unroll
            for (int s = 16; s >= 1; s >>= 1) {
                const int cl = __popc(x & ((1u << s) - 1u));
                if (r >= cl) {
                    r -= cl;
                    x >>= s;
                    c += s;
                }
            }
            const int nb = min(32, T - base);   // a multiple of 4
            const int k_last = __shfl_sync(0xffffffffu, k, nb - 1);
            if (t >= T) k = k_last;   // past the items: the last group again, with codes 0
            const uint32_t off = real ? (uint32_t) (wb + k) * gbytes + (uint32_t) c * col_stride : ~0u;
            const int q = real ? (int) reinterpret_cast<const int8_t*>(sq + (wb + k) * kSpQ8 + 4)[c] : 0;
            // lane 4u: the codes of items 4u .. 4u + 3 as the four bytes of one word
            const uint32_t q1 = __shfl_down_sync(0xffffffffu, (uint32_t) q, 1);
            const uint32_t q2 = __shfl_down_sync(0xffffffffu, (uint32_t) q, 2);
            const uint32_t q3 = __shfl_down_sync(0xffffffffu, (uint32_t) q, 3);
            const uint32_t Q = ((uint32_t) q & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | (q3 << 24);
            uint32_t wv[32];
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const uint32_t oj = __shfl_sync(0xffffffffu, off, j);
                wv[j] = oj != ~0u ? sp_load_col<CH>(colbase + oj) : 0u;
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int ku = __shfl_sync(0xffffffffu, k, 4 * u);
                const int Qu = (int) __shfl_sync(0xffffffffu, Q, 4 * u);
                if (ku != cur) {
                    if (cur >= 0) flush();
                    cur = ku;
                }
                uint32_t cwv[4][NW];
#pragma unroll
                for (int i = 0; i < 4; ++i) sp_decode<CH>(wv[4 * u + i], cwv[i]);
#pragma unroll
                for (int h = 0; h < NW; ++h) {
                    const uint32_t a = __byte_perm(cwv[0][h], cwv[1][h], 0x5140u), bb = __byte_perm(cwv[0][h], cwv[1][h], 0x7362u);
                    const uint32_t cc = __byte_perm(cwv[2][h], cwv[3][h], 0x5140u), dd = __byte_perm(cwv[2][h], cwv[3][h], 0x7362u);
                    isum[4 * h + 0] = __dp4a((int) __byte_perm(a, cc, 0x5410u), Qu, isum[4 * h + 0]);
                    isum[4 * h + 1] = __dp4a((int) __byte_perm(a, cc, 0x7632u), Qu, isum[4 * h + 1]);
                    if constexpr (CH > 1) {
                        isum[4 * h + 2] = __dp4a((int) __byte_perm(bb, dd, 0x5410u), Qu, isum[4 * h + 2]);
                        isum[4 * h + 3] = __dp4a((int) __byte_perm(bb, dd, 0x7632u), Qu, isum[4 * h + 3]);
                    }
                }
            }
        }
        if (cur >= 0) flush();
    }
}

// Grid (n_embd / (64 * CH), entries striding: block row y takes the call's entries y, y + gridDim.y, ...), 32 * kSpWarps
// threads, sp_smem_bytes(n_ff / 32, CH) of dynamic shared memory.
template<bool DEP, int CH>
__global__ void __launch_bounds__(kSpWarps * 32, kSpMinBlocks) native_down_colmajor_sparse_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst, const block_q8_1* __restrict__ hq,
    const uint32_t* __restrict__ act_mask, NativeExpertLayout L, float* __restrict__ out) {
    constexpr int ROWS = 64 * CH, R = 2 * CH;
    extern __shared__ __align__(16) uint8_t sp_smem[];
    if constexpr (DEP) {
        pdl_wait();
        pdl_launch_dependents();
    }
    const int ng_exp = *n_groups;
    const int e_end = grp_start[ng_exp];
    const int n_embd = (int) L.n_embd, ng = (int) (L.n_ff >> 5);
    const int r0 = (int) blockIdx.x * ROWS;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint8_t* sq = sp_smem;
    uint8_t* ssc = sp_smem + sp_a_bytes(ng, CH);
    float* sred = reinterpret_cast<float*>(sp_smem);
    const size_t gbytes = (size_t) n_embd * 17u;
    const bool q16 = (ng & 3) == 0;   // an entry's q8_1 row is whole 16-byte words
    const int cw0 = (warp * ng) / kSpWarps, cw1 = ((warp + 1) * ng) / kSpWarps;
    const uint8_t* hqb = reinterpret_cast<const uint8_t*>(hq);
    const int lo = ((lane * CH) >> 5) * 64 + ((lane * CH) & 31);
    int g = 0, staged = -1;   // the entry's group (grp_start[g] <= e < grp_start[g + 1]) and the one whose scales are in ssc

    for (int e = grp_start[0] + (int) blockIdx.y; e < e_end; e += gridDim.y) {
        // every warp finds the group itself, 32 bounds a step from the last one (entries only grow)
        for (;; g += 32) {
            const int gi = g + lane;
            const uint32_t past = __ballot_sync(0xffffffffu, gi < ng_exp && grp_start[gi + 1] > e);
            if (past) {
                g += __ffs(past) - 1;
                break;
            }
        }
        const uint8_t* wd = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.down_off;
        // stage the entry's q8_1 row and, when the expert changes, its rows' scales of every group
        const uint8_t* hrow = hqb + (size_t) e * ng * kSpQ8;
        if (q16) {
            for (int u = threadIdx.x; u < ng * kSpQ8 / 16; u += kSpWarps * 32) mxfp4_cp_async_ca_16(sq + u * 16, hrow + u * 16);
        } else {
            for (int u = threadIdx.x; u < ng * kSpQ8 / 4; u += kSpWarps * 32) sp_cp_async_4(sq + u * 4, hrow + u * 4);
        }
        if (g != staged) {
            constexpr int kParts = ROWS / 16;
            for (int u = threadIdx.x; u < ng * kParts; u += kSpWarps * 32) {
                const int cg = u / kParts, p = u - cg * kParts;
                mxfp4_cp_async_ca_16(ssc + cg * ROWS + p * 16, wd + (size_t) cg * gbytes + r0 + p * 16);
            }
            staged = g;
        }
        mxfp4_cp_async_commit();
        mxfp4_cp_async_wait<0>();
        __syncthreads();
        float acc[R];
        sp_entry<CH>(wd, n_embd, ng, r0, act_mask + (size_t) e * ng, sq, ssc, cw0, cw1, lane, acc);
        __syncthreads();   // every warp is done with sq: its partial rows go in its place
#pragma unroll
        for (int b = 0; b < R; ++b) sred[warp * ROWS + sp_row(b, lo)] = acc[b];
        __syncthreads();
        if ((int) threadIdx.x < ROWS) {   // the warps' partial rows in warp order
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kSpWarps; ++w) sum += sred[w * ROWS + threadIdx.x];
            out[(size_t) ent_dst[e] * n_embd + r0 + threadIdx.x] = sum;
        }
        __syncthreads();
    }
}

// The rows a block takes at this n_embd: 128 where it divides, else 64 (0: neither).
inline int sp_ch(int64_t n_embd) {
    return n_embd % 128 == 0 ? 2 : (n_embd % 64 == 0 ? 1 : 0);
}

// Whether the column-major sparse down kernel takes L: MXFP4 down rows of a gateless expert in the column-major layout,
// n_embd a multiple of 64 and n_ff of 32, 16-byte aligned groups, the shared memory within the opt-in limit.
inline bool mxfp4_down_sparse_usable(const NativeExpertLayout& L) {
    if (!L.colmajor_down || L.d_type != 39 || !(L.relu2_cap > 0.0f) || L.n_embd <= 0 || L.n_ff <= 0 ||
        L.n_embd % 64 != 0 || L.n_ff % 32 != 0 || L.down_off % 16 != 0)
        return false;
    const int ch = sp_ch(L.n_embd);
    return ch > 0 && sp_smem_bytes((int) (L.n_ff / 32), ch) <= 96 * 1024;
}

// The smem opt-in, once a device per kernel instance.
template<bool DEP, int CH>
inline bool sp_opt_in(size_t smem) {
    static std::atomic<int> ok[64];   // 0 unknown, 1 raised to 96 KiB, 2 failed
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return smem <= 48 * 1024; }
    if (smem <= 48 * 1024) return true;
    int v = ok[dev].load(std::memory_order_acquire);
    if (v == 0) {
        v = cudaFuncSetAttribute(native_down_colmajor_sparse_kernel<DEP, CH>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 96 * 1024) == cudaSuccess ? 1 : 2;
        if (v == 2) (void) cudaGetLastError();
        ok[dev].store(v, std::memory_order_release);
    }
    return v == 1;
}

template<int CH>
inline void launch_down_sparse_ch(unsigned gy, cudaStream_t s, bool dep, const unsigned long long* grp_ptr,
                                  const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                  const block_q8_1* hq, const uint32_t* act_mask, const NativeExpertLayout& L, float* out) {
    const size_t smem = sp_smem_bytes((int) (L.n_ff / 32), CH);
    const dim3 grid((unsigned) (L.n_embd / (64 * CH)), gy);
    if (dep) {
        if (!sp_opt_in<true, CH>(smem)) {
            basalt::log::error("basalt", "native_down_colmajor_sparse: dynamic shared memory opt-in (%zu B) failed", smem);
            std::exit(1);
        }
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(kSpWarps * 32);
        cfg.dynamicSmemBytes = smem;
        cfg.stream = s;
        cfg.attrs = at;
        cfg.numAttrs = 1;
        (void) cudaLaunchKernelEx(&cfg, native_down_colmajor_sparse_kernel<true, CH>, grp_ptr, grp_start, n_groups, ent_dst,
                                  hq, act_mask, L, out);   // an error stays for the caller's check
    } else {
        if (!sp_opt_in<false, CH>(smem)) {
            basalt::log::error("basalt", "native_down_colmajor_sparse: dynamic shared memory opt-in (%zu B) failed", smem);
            std::exit(1);
        }
        native_down_colmajor_sparse_kernel<false, CH><<<grid, kSpWarps * 32, smem, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq,
                                                                               act_mask, L, out);
    }
}

inline void launch_down_sparse(unsigned gy, cudaStream_t s, bool dep, const unsigned long long* grp_ptr,
                               const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                               const block_q8_1* hq, const uint32_t* act_mask, const NativeExpertLayout& L, float* out) {
    if (sp_ch(L.n_embd) == 2) launch_down_sparse_ch<2>(gy, s, dep, grp_ptr, grp_start, n_groups, ent_dst, hq, act_mask, L, out);
    else launch_down_sparse_ch<1>(gy, s, dep, grp_ptr, grp_start, n_groups, ent_dst, hq, act_mask, L, out);
}

}  // namespace
}  // namespace basalt::kernels
