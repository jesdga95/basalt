// src/models/qwen4exp/kernels/i8p_head.cu - see include/basalt/models/qwen4exp/kernels/i8p_head.hpp.
//
// Full-head screening over 1..8 columns walks 32-row superblocks (i8p.cuh) with a 3-stage 24 KiB bulk-copy ring (two
// 512-value K-groups per stage) feeding two independent consumer warps (16 rows each, int8 m16n8k32 tensor cores from
// decoded plane words in registers and activations in shared memory), skipping each superblock's trailing 16 KiB low
// plane. Full-head exact passes stream one 512-value K-group per stage (12 KiB hi6 + 4 KiB low) through a 3-stage
// bulk-copy ring with the same two independent consumer warps. Sparse listed rows and screening survivors use the
// warp-per-row exact pass.
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/i8p.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "smem_opt_in.cuh"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace basalt::kernels {
namespace {

constexpr int WARP = 32, WPB = 8, NT = WARP * WPB;
constexpr int kCols = 8;            // the widest window the head kernels take directly
constexpr int VHIST = 1024;         // bins per column of the disjoint-chunk maximum histogram
constexpr float VBIN = 8.0f;        // bins per logit unit, centred on zero
constexpr int VTARGET = 2048;       // target disjoint warp-chunk maxima in the histogram (independent of SM count)
constexpr int kListCap = 1024;      // rows per block of the exact pass over a list

#if BASALT_CUDA_CC >= 90
// TMA + int8 tensor-core pipeline: 2 independent consumer warps (16 rows each) + 1 producer warp (96 threads).
// Screen: 3 stages x 24 KiB (2 K-groups of hi6 for 32 rows) + 16 KiB sx in SMEM (88 KiB total).
// Exact:  3 stages x 16 KiB (1 K-group: 12 KiB hi6 + 4 KiB low for 32 rows) + 16 KiB sx in SMEM (64 KiB total).
constexpr int kTcCW = 2, kTcWarps = kTcCW + 1, kTcNT = kTcWarps * WARP;
constexpr int kSxBytes = i8p::kBlocks * kCols * 8 * 4;                          // 16384 B: sx[64][8][8]
constexpr int kScreenStages = 3;
constexpr int kScreenStageBytes = 2 * i8p::kSuperGroupHiBytes;                  // 24576 B (24 KiB: 2 K-groups)
constexpr int kScreenSmem = kScreenStages * kScreenStageBytes + kSxBytes;       // 90112 B (88 KiB)
constexpr int kExactStages = 3;
constexpr int kExactStageBytes = i8p::kSuperGroupHiBytes + i8p::kSuperGroupLowBytes;  // 16384 B (16 KiB: 1 K-group)
constexpr int kExactSmem = kExactStages * kExactStageBytes + kSxBytes;          // 65536 B (64 KiB)
#endif

struct VScratch {   // the screen's last block clears the histogram and the counter for the next call
    unsigned hist[kCols][VHIST];
    float thr[kCols];
    unsigned done;
};

// prefill/i8_gemm's epilogue (i8_value): the int32 sum, then the token's scale, then the row's
__device__ __forceinline__ float i8_value(int acc, float sa, float sw) { return __fmul_rn(__fmul_rn((float) acc, sa), sw); }

#if BASALT_CUDA_CC >= 90
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

__device__ __forceinline__ uint64_t evict_first_policy() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ void bar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(n) : "memory");
}

__device__ __forceinline__ void bar_wait(uint64_t* b, uint32_t phase) {
    asm volatile("{\n.reg .pred done;\nwait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra end_%=;\nbra wait_%=;\nend_%=:\n}\n" ::"r"(smem_u32(b)), "r"(phase), "r"(0x989680u)
                 : "memory");
}

__device__ __forceinline__ void bar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}

__device__ __forceinline__ void bar_expect_arrive(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void fence_reads() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* b, uint64_t pol) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)), "l"(pol) : "memory");
}

__device__ __forceinline__ void mma_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// lane L's blocks of row `row` (L and L + 32): four groups of 384 B hi6 and 128 B low per row
template <bool Low, bool Stream>
__device__ __forceinline__ void load_row(const uint8_t* __restrict__ w, int row, int lane, i8p::Block (&b)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int blk = lane + 32 * i;
        const uint4* n = reinterpret_cast<const uint4*>(w + i8p::nib_at(row, blk));
        const uint2* t = reinterpret_cast<const uint2*>(w + i8p::top_at(row, blk));
        const uint2* l = reinterpret_cast<const uint2*>(w + i8p::low_at(row, blk));
        if constexpr (Stream) {
            b[i].nib = __ldcs(n);
            b[i].top = __ldcs(t);
            if constexpr (Low) b[i].low = __ldcs(l);
        } else {
            b[i].nib = __ldg(n);
            b[i].top = __ldg(t);
            if constexpr (Low) b[i].low = __ldg(l);
        }
    }
}

// the window's codes in shared memory, [column][half of a block][block]: lane L's reads of a block are contiguous.
// x is the launch before's output: plain loads (no __ldg), after the wait.
template <int NC>
__device__ __forceinline__ void load_x(const int8_t* x, int4 (&sx)[kCols][2][i8p::kBlocks]) {
    for (int i = threadIdx.x; i < NC * 2 * i8p::kBlocks; i += blockDim.x) {
        const int j = i / (2 * i8p::kBlocks), h = (i / i8p::kBlocks) % 2, b = i % i8p::kBlocks;
        sx[j][h][b] = *reinterpret_cast<const int4*>(x + (size_t) j * i8p::kIn + 32 * b + 16 * h);
    }
}

#if BASALT_CUDA_CC >= 90
// the window's codes in shared memory for m16n8k32, [block][column][word 0..7] (plain loads after pdl_wait).
template <int NC>
__device__ __forceinline__ void load_x_tc(const int8_t* x, uint32_t (*sx)[kCols][8]) {
    for (int i = threadIdx.x; i < NC * 2 * i8p::kBlocks; i += blockDim.x) {
        const int j = i / (2 * i8p::kBlocks), h = (i / i8p::kBlocks) % 2, b = i % i8p::kBlocks;
        const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t) j * i8p::kIn + 32 * b + 16 * h);
        *reinterpret_cast<uint4*>(&sx[b][j][4 * h]) = v;
    }
}
#endif

// a block's eight words against the column's 32 codes of that block
__device__ __forceinline__ int dot_block(const uint32_t (&w)[8], int4 a, int4 e, int s) {
    s = __dp4a((int) w[0], a.x, s);
    s = __dp4a((int) w[1], a.y, s);
    s = __dp4a((int) w[2], a.z, s);
    s = __dp4a((int) w[3], a.w, s);
    s = __dp4a((int) w[4], e.x, s);
    s = __dp4a((int) w[5], e.y, s);
    s = __dp4a((int) w[6], e.z, s);
    return __dp4a((int) w[7], e.w, s);
}

// The row's exact sums for NC columns, summed over the warp: every lane ends with all of them.
template <int NC>
__device__ __forceinline__ void row_sums(const i8p::Block (&b)[2], const int4 (&sx)[kCols][2][i8p::kBlocks], int lane,
                                         int (&s)[NC]) {
    uint32_t q[2][8];
    i8p::codes(b[0], q[0]);
    i8p::codes(b[1], q[1]);
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        int v = dot_block(q[0], sx[j][0][lane], sx[j][1][lane], 0);
        v = dot_block(q[1], sx[j][0][lane + 32], sx[j][1][lane + 32], v);
        s[j] = __reduce_add_sync(0xffffffffu, v);
    }
}

// The exact pass. Every row (k null or 0): one resident wave walks the rows (ids[i], or i), a warp a row, the next row
// loaded while this one is computed. Otherwise a slice of rows per block: the (row, column) pairs whose upper edge in y
// reaches the column's threshold, a warp per listed row.
template <int NC>
__global__ void __launch_bounds__(NT) i8p_rows_kernel(const uint8_t* __restrict__ w, const float* __restrict__ sw,
                                                  const int8_t* x, const float* xs, float* __restrict__ y, int n_rows,
                                                  int ld, const int32_t* ids, int per_block, const int* __restrict__ k,
                                                  const VScratch* __restrict__ vs) {
    __shared__ __align__(16) int4 sx[kCols][2][i8p::kBlocks];
    __shared__ float sa[kCols];
    __shared__ uint32_t list[kListCap];
    __shared__ int cnt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = k != nullptr ? __ldg(k) : 0;   // set before the launch
    i8p::Block cur[2], nxt[2];
    if (keep == 0) {
        const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
        // the weights are constant: the first row before the wait (a listed row's id may be the launch before's output)
        if (ids == nullptr && row0 < n_rows) load_row<true, true>(w, row0, lane, cur);
        pdl_wait();
        if (ids != nullptr && row0 < n_rows) load_row<true, false>(w, max(ids[row0], 0), lane, cur);
        load_x<NC>(x, sx);
        if (tid < NC) sa[tid] = xs[tid];
        __syncthreads();
        for (int i = row0; i < n_rows; i += stride) {
            const int r = ids != nullptr ? max(ids[i], 0) : i;
            if (i + stride < n_rows) {
                const int rn = ids != nullptr ? max(ids[i + stride], 0) : i + stride;
                if (ids != nullptr) load_row<true, false>(w, rn, lane, nxt);
                else load_row<true, true>(w, rn, lane, nxt);
            }
            int s[NC];
            row_sums<NC>(cur, sx, lane, s);
            const float swr = __ldg(sw + r);
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j) y[(size_t) j * ld + i] = i8_value(s[j], sa[j], swr);
            cur[0] = nxt[0];
            cur[1] = nxt[1];
        }
        return;
    }
    pdl_wait();
    const int r0 = blockIdx.x * per_block, r1 = min(n_rows, r0 + per_block);
    load_x<NC>(x, sx);
    if (tid < NC) sa[tid] = xs[tid];
    if (tid == 0) cnt = 0;
    __syncthreads();
    {
        float thr[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) thr[j] = __ldcg(&vs->thr[j]);
        for (int i = tid; i < r1 - r0; i += blockDim.x) {
            uint32_t m = 0u;
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (!(__ldcg(y + (size_t) j * ld + r0 + i) < thr[j])) m |= 1u << j;   // NaN: scored
            if (m != 0u) list[atomicAdd(&cnt, 1)] = (uint32_t) i | m << 16;
        }
    }
    __syncthreads();
    const int n = cnt;
    if (warp < n) load_row<true, false>(w, r0 + (int) (list[warp] & 0xffffu), lane, cur);
    for (int i = warp; i < n; i += WPB) {
        if (i + WPB < n) load_row<true, false>(w, r0 + (int) (list[i + WPB] & 0xffffu), lane, nxt);
        int s[NC];
        row_sums<NC>(cur, sx, lane, s);
        const uint32_t e = list[i];
        const int r = r0 + (int) (e & 0xffffu);
        const float swr = __ldg(sw + r);
#pragma unroll
        for (int j = 0; j < NC; ++j)
            if (lane == j && ((e >> (16 + j)) & 1u)) y[(size_t) j * ld + r] = i8_value(s[j], sa[j], swr);
        cur[0] = nxt[0];
        cur[1] = nxt[1];
    }
}

#if BASALT_CUDA_CC >= 90
// Flush one consumer warp's disjoint chunk of rows' maximum lower edges for column pair (2*tid4, 2*tid4+1).
template <int NC>
__device__ __forceinline__ void emit_max_pair(float& lmax0, float& lmax1, const int* bad, int gid, int tid4, VScratch* vs) {
#pragma unroll
    for (int o = 4; o <= 16; o <<= 1) {
        lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffffu, lmax0, o));
        lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffffu, lmax1, o));
    }
    if (gid == 0) {
        const int c0 = 2 * tid4, c1 = c0 + 1;
        if (c0 < NC && !bad[c0] && lmax0 > __int_as_float(0xff800000)) {
            const float m = fminf(fmaxf(lmax0, -1000.0f), 1000.0f);
            const int bin = min(VHIST - 1, max(0, (int) floorf(m * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[c0][bin], 1u);
        }
        if (c1 < NC && !bad[c1] && lmax1 > __int_as_float(0xff800000)) {
            const float m = fminf(fmaxf(lmax1, -1000.0f), 1000.0f);
            const int bin = min(VHIST - 1, max(0, (int) floorf(m * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[c1][bin], 1u);
        }
    }
    lmax0 = __int_as_float(0xff800000);
    lmax1 = __int_as_float(0xff800000);
}

// Every row's upper edge into y; each consumer warp walks 16 rows per 32-row superblock independently across two 24 KiB
// bulk-copy stages (3-stage ring, activations in shared memory, no inter-warp reduction) and flushes disjoint row-chunk
// maximum lower edges to the histogram. The last block turns the histogram into the columns' thresholds.
template <int NC>
__global__ void __launch_bounds__(kTcNT, 1) i8p_screen_kernel(const uint8_t* __restrict__ w, const float* __restrict__ sw,
                                                              const int8_t* x, const float* xs, float* __restrict__ y,
                                                              int n_out, int ld, const int* __restrict__ k,
                                                              VScratch* __restrict__ vs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* buf = smem;
    auto* sx = reinterpret_cast<uint32_t (*)[kCols][8]>(smem + kScreenStages * kScreenStageBytes);
    __shared__ uint64_t full[kScreenStages], empty[kScreenStages];
    __shared__ int off[kCols][2];   // the sum's offsets of the lower and upper edge: -128 sum x + 3 sum_{x<0|x>0} x
    __shared__ float sa[kCols];
    __shared__ int bad[kCols];
    __shared__ bool last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = __ldg(k);   // set before the launch
    const int n_sb = n_out / i8p::kSuperRows;
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kScreenStages; ++s) {
            bar_init(full + s, 1);
            bar_init(empty + s, kTcCW);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const uint64_t pol = evict_first_policy();
    // weights are constant: prefetch the first 24 KiB half-superblock before the wait
    if (keep != 0 && warp == kTcCW && lane == 0 && (int) blockIdx.x < n_sb) {
        bar_expect_arrive(full + 0, kScreenStageBytes);
        bulk_g2s(buf, w + (size_t) blockIdx.x * i8p::kSuperBytes, kScreenStageBytes, full + 0, pol);
    }
    pdl_wait();
    if (keep == 0) return;   // the exact pass takes every row
    load_x_tc<NC>(x, sx);
    if (tid < NC) {
        sa[tid] = xs[tid];
        bad[tid] = (__float_as_uint(sa[tid]) & 0x7f800000u) == 0x7f800000u;   // not finite: every row exact
    }
    __syncthreads();
    // the column sums from sx in shared memory
    for (int j = warp; j < NC; j += kTcWarps) {
        int sum = 0, sabs = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int blk = lane + 32 * i;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int v = (int) sx[blk][j][c];
                sum = __dp4a(v, 0x01010101, sum);
                sabs = __dp4a((int) __vabs4((unsigned) v), 0x01010101, sabs);
            }
        }
        sum = __reduce_add_sync(0xffffffffu, sum);
        sabs = __reduce_add_sync(0xffffffffu, sabs);
        if (lane == 0) {
            off[j][0] = -128 * sum + 3 * ((sum - sabs) / 2);
            off[j][1] = -128 * sum + 3 * ((sum + sabs) / 2);
        }
    }
    __syncthreads();
    if (warp == kTcCW) {
        if (lane == 0) {
            int st = 1;
            uint32_t ph = 0;
            for (int sb = (int) blockIdx.x; sb < n_sb; sb += (int) gridDim.x) {
                const uint8_t* sbp = w + (size_t) sb * i8p::kSuperBytes;
                const int h0 = sb == (int) blockIdx.x ? 1 : 0;
                for (int h = h0; h < 2; ++h) {
                    bar_wait(empty + st, ph ^ 1u);
                    bar_expect_arrive(full + st, kScreenStageBytes);
                    bulk_g2s(buf + st * kScreenStageBytes, sbp + (size_t) h * kScreenStageBytes, kScreenStageBytes,
                             full + st, pol);
                    if (++st == kScreenStages) { st = 0; ph ^= 1u; }
                }
            }
        }
    } else {
        const int gid = lane >> 2, tid4 = lane & 3;
        const int p = ((tid4 & 1) << 1) | (tid4 >> 1);   // quarter index: (0,2,1,3) for tid4=(0,1,2,3)
        const bool odd = (tid4 & 1) != 0;
        const int row_a = warp * 16 + gid, row_b = row_a + 8;
        const int col0 = 2 * tid4, col1 = col0 + 1;
        const int lo0 = col0 < NC ? off[col0][0] : 0, hi0 = col0 < NC ? off[col0][1] : 0;
        const int lo1 = col1 < NC ? off[col1][0] : 0, hi1 = col1 < NC ? off[col1][1] : 0;
        const float sa0 = col0 < NC ? sa[col0] : 0.0f, sa1 = col1 < NC ? sa[col1] : 0.0f;
        const int chunk_sb = max(1, (n_sb * kTcCW) / VTARGET);
        int sub_cnt = 0;
        float lmax0 = __int_as_float(0xff800000), lmax1 = __int_as_float(0xff800000);
        int st = 0;
        uint32_t ph = 0;
        for (int sb = (int) blockIdx.x; sb < n_sb; sb += (int) gridDim.x) {
            int acc[4] = {0, 0, 0, 0};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                bar_wait(full + st, ph);
                const uint8_t* stage = buf + st * kScreenStageBytes;
#pragma unroll
                for (int kg_l = 0; kg_l < 2; ++kg_l) {
                    const int kg = h * 2 + kg_l;
                    const uint8_t* ra = stage + (size_t) kg_l * i8p::kSuperGroupHiBytes + (size_t) row_a * i8p::kGroupHiBytes;
                    const uint8_t* rb = stage + (size_t) kg_l * i8p::kSuperGroupHiBytes + (size_t) row_b * i8p::kGroupHiBytes;
#pragma unroll
                    for (int kt_l = 0; kt_l < i8p::kGroupTiles; ++kt_l) {
                        const uint8_t* ta_base = ra + kt_l * i8p::kTileHiBytes;
                        const uint8_t* tb_base = rb + kt_l * i8p::kTileHiBytes;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t na = *reinterpret_cast<const uint32_t*>(ta_base + j * 16 + p * 4);
                            const uint32_t ta = *reinterpret_cast<const uint32_t*>(ta_base + 64 + j * 8 + (p >> 1) * 4);
                            const uint32_t nb = *reinterpret_cast<const uint32_t*>(tb_base + j * 16 + p * 4);
                            const uint32_t tb = *reinterpret_cast<const uint32_t*>(tb_base + 64 + j * 8 + (p >> 1) * 4);
                            uint32_t ha0, ha1, hb0, hb1;
                            q80p::hi6(na, ta, p, ha0, ha1);
                            q80p::hi6(nb, tb, p, hb0, hb1);
                            const uint32_t exa = __shfl_xor_sync(0xffffffffu, odd ? ha0 : ha1, 1);
                            const uint32_t exb = __shfl_xor_sync(0xffffffffu, odd ? hb0 : hb1, 1);
                            const uint32_t a0 = odd ? exa : ha0, a2 = odd ? ha1 : exa;
                            const uint32_t a1 = odd ? exb : hb0, a3 = odd ? hb1 : exb;
                            const int blk = kg * 16 + kt_l * 4 + j;
                            const uint32_t b0 = gid < NC ? sx[blk][gid][tid4] : 0u;
                            const uint32_t b1 = gid < NC ? sx[blk][gid][4 + tid4] : 0u;
                            mma_s8(acc, a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
                fence_reads();
                __syncwarp();
                if (lane == 0) bar_arrive(empty + st);
                if (++st == kScreenStages) { st = 0; ph ^= 1u; }
            }
            const int r_a = sb * i8p::kSuperRows + row_a, r_b = sb * i8p::kSuperRows + row_b;
            const float sw_a = __ldg(sw + r_a), sw_b = __ldg(sw + r_b);
            if (col0 < NC) {
                y[(size_t) col0 * ld + r_a] = i8_value(4 * acc[0] + hi0, sa0, sw_a);
                y[(size_t) col0 * ld + r_b] = i8_value(4 * acc[2] + hi0, sa0, sw_b);
                lmax0 = fmaxf(lmax0, fmaxf(i8_value(4 * acc[0] + lo0, sa0, sw_a), i8_value(4 * acc[2] + lo0, sa0, sw_b)));
            }
            if (col1 < NC) {
                y[(size_t) col1 * ld + r_a] = i8_value(4 * acc[1] + hi1, sa1, sw_a);
                y[(size_t) col1 * ld + r_b] = i8_value(4 * acc[3] + hi1, sa1, sw_b);
                lmax1 = fmaxf(lmax1, fmaxf(i8_value(4 * acc[1] + lo1, sa1, sw_a), i8_value(4 * acc[3] + lo1, sa1, sw_b)));
            }
            if (++sub_cnt == chunk_sb) {
                emit_max_pair<NC>(lmax0, lmax1, bad, gid, tid4, vs);
                sub_cnt = 0;
            }
        }
        if (sub_cnt > 0) emit_max_pair<NC>(lmax0, lmax1, bad, gid, tid4, vs);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicInc(&vs->done, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const unsigned want = (unsigned) min(max(keep, 1), kI8pKeepMax);
    for (int c = warp; c < NC; c += kTcWarps) {
        unsigned v[VHIST / 32], tot[VHIST / 32];   // lane l of row i: bin 32 i + l
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int rw = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (rw < 0) {
                if (run + tot[i] >= want) { rw = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (rw >= 0) {
            unsigned suf = row_v;   // this bin's count and those of the bins above it in the row
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
            bin = rw * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)   // fewer than K maxima, the lowest bin, or a column without a finite scale: every row
            vs->thr[c] = bin > 0 && !bad[c] ? (float) (bin - VHIST / 2) / VBIN : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
#else
    (void) w; (void) sw; (void) x; (void) xs; (void) y; (void) n_out; (void) ld; (void) k; (void) vs;
    __trap();
#endif
}

// Exact 8-bit full-head pass over 1..8 columns: 3-stage 16 KiB K-group bulk-copy ring feeding two independent consumer
// warps (16 rows each, m16n8k32 tensor cores, no inter-warp reduction).
template <int NC>
__global__ void __launch_bounds__(kTcNT, 1) i8p_exact_kernel(const uint8_t* __restrict__ w, const float* __restrict__ sw,
                                                             const int8_t* x, const float* xs, float* __restrict__ y,
                                                             int n_rows, int ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* buf = smem;
    auto* sx = reinterpret_cast<uint32_t (*)[kCols][8]>(smem + kExactStages * kExactStageBytes);
    __shared__ uint64_t full[kExactStages], empty[kExactStages];
    __shared__ float sa[kCols];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n_sb = n_rows / i8p::kSuperRows;
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kExactStages; ++s) {
            bar_init(full + s, 1);
            bar_init(empty + s, kTcCW);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const uint64_t pol = evict_first_policy();
    const auto issue = [&](uint8_t* dst, int sb, int kg, uint64_t* bar) {
        const uint8_t* sbp = w + (size_t) sb * i8p::kSuperBytes;
        bar_expect_arrive(bar, kExactStageBytes);
        bulk_g2s(dst, sbp + (size_t) kg * i8p::kSuperGroupHiBytes, i8p::kSuperGroupHiBytes, bar, pol);
        bulk_g2s(dst + i8p::kSuperGroupHiBytes, sbp + i8p::kSuperLowOff + (size_t) kg * i8p::kSuperGroupLowBytes,
                 i8p::kSuperGroupLowBytes, bar, pol);
    };
    if (warp == kTcCW && lane == 0 && (int) blockIdx.x < n_sb) issue(buf, (int) blockIdx.x, 0, full + 0);
    pdl_wait();
    load_x_tc<NC>(x, sx);
    if (tid < NC) sa[tid] = xs[tid];
    __syncthreads();
    if (warp == kTcCW) {
        if (lane == 0) {
            int st = 1;
            uint32_t ph = 0;
            bool first = true;
            for (int sb = (int) blockIdx.x; sb < n_sb; sb += (int) gridDim.x) {
#pragma unroll
                for (int kg = 0; kg < i8p::kGroups; ++kg) {
                    if (first) { first = false; continue; }
                    bar_wait(empty + st, ph ^ 1u);
                    issue(buf + st * kExactStageBytes, sb, kg, full + st);
                    if (++st == kExactStages) { st = 0; ph ^= 1u; }
                }
            }
        }
        return;
    }
    const int gid = lane >> 2, tid4 = lane & 3;
    const int p = ((tid4 & 1) << 1) | (tid4 >> 1);
    const bool odd = (tid4 & 1) != 0;
    const int row_a = warp * 16 + gid, row_b = row_a + 8;
    const int col0 = 2 * tid4, col1 = col0 + 1;
    const float sa0 = col0 < NC ? sa[col0] : 0.0f, sa1 = col1 < NC ? sa[col1] : 0.0f;
    int st = 0;
    uint32_t ph = 0;
    for (int sb = (int) blockIdx.x; sb < n_sb; sb += (int) gridDim.x) {
        int acc[4] = {0, 0, 0, 0};
#pragma unroll 1
        for (int kg = 0; kg < i8p::kGroups; ++kg) {
            bar_wait(full + st, ph);
            const uint8_t* stage = buf + st * kExactStageBytes;
            const uint8_t* ra = stage + (size_t) row_a * i8p::kGroupHiBytes;
            const uint8_t* rb = stage + (size_t) row_b * i8p::kGroupHiBytes;
            const uint8_t* la_row = stage + i8p::kSuperGroupHiBytes + (size_t) row_a * i8p::kGroupLowBytes;
            const uint8_t* lb_row = stage + i8p::kSuperGroupHiBytes + (size_t) row_b * i8p::kGroupLowBytes;
#pragma unroll
            for (int kt_l = 0; kt_l < i8p::kGroupTiles; ++kt_l) {
                const uint8_t* ta_base = ra + kt_l * i8p::kTileHiBytes;
                const uint8_t* tb_base = rb + kt_l * i8p::kTileHiBytes;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int lb_i = kt_l * 4 + j;
                    const int blk = kg * 16 + lb_i;
                    const uint32_t na = *reinterpret_cast<const uint32_t*>(ta_base + j * 16 + p * 4);
                    const uint32_t ta = *reinterpret_cast<const uint32_t*>(ta_base + 64 + j * 8 + (p >> 1) * 4);
                    const uint32_t la = *reinterpret_cast<const uint32_t*>(la_row + lb_i * 8 + (p >> 1) * 4);
                    const uint32_t nb = *reinterpret_cast<const uint32_t*>(tb_base + j * 16 + p * 4);
                    const uint32_t tb = *reinterpret_cast<const uint32_t*>(tb_base + 64 + j * 8 + (p >> 1) * 4);
                    const uint32_t lb = *reinterpret_cast<const uint32_t*>(lb_row + lb_i * 8 + (p >> 1) * 4);
                    int qa0, qa1, qb0, qb1;
                    q80p::codes(na, ta, la, p, qa0, qa1);
                    q80p::codes(nb, tb, lb, p, qb0, qb1);
                    const uint32_t exa = __shfl_xor_sync(0xffffffffu, odd ? (uint32_t) qa0 : (uint32_t) qa1, 1);
                    const uint32_t exb = __shfl_xor_sync(0xffffffffu, odd ? (uint32_t) qb0 : (uint32_t) qb1, 1);
                    const uint32_t a0 = odd ? exa : (uint32_t) qa0, a2 = odd ? (uint32_t) qa1 : exa;
                    const uint32_t a1 = odd ? exb : (uint32_t) qb0, a3 = odd ? (uint32_t) qb1 : exb;
                    const uint32_t b0 = gid < NC ? sx[blk][gid][tid4] : 0u;
                    const uint32_t b1 = gid < NC ? sx[blk][gid][4 + tid4] : 0u;
                    mma_s8(acc, a0, a1, a2, a3, b0, b1);
                }
            }
            fence_reads();
            __syncwarp();
            if (lane == 0) bar_arrive(empty + st);
            if (++st == kExactStages) { st = 0; ph ^= 1u; }
        }
        const int r_a = sb * i8p::kSuperRows + row_a, r_b = sb * i8p::kSuperRows + row_b;
        const float sw_a = __ldg(sw + r_a), sw_b = __ldg(sw + r_b);
        if (col0 < NC) {
            y[(size_t) col0 * ld + r_a] = i8_value(acc[0], sa0, sw_a);
            y[(size_t) col0 * ld + r_b] = i8_value(acc[2], sa0, sw_b);
        }
        if (col1 < NC) {
            y[(size_t) col1 * ld + r_a] = i8_value(acc[1], sa1, sw_a);
            y[(size_t) col1 * ld + r_b] = i8_value(acc[3], sa1, sw_b);
        }
    }
#else
    (void) w; (void) sw; (void) x; (void) xs; (void) y; (void) n_rows; (void) ld;
    __trap();
#endif
}

// One resident wave of each kernel: the screen's grid is sized for eight columns at every column count (its blocks, so
// its thresholds, do not depend on the window's width), and dynamic shared-memory opt-in is cached per device.
template <int NC>
void grids(int& screen, int& exact, int& rows) {
    static std::atomic<bool> set[64];
    static int g[64][3];
    const int dev = opt_in_device("i8p head");
    if (!set[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!set[dev].load(std::memory_order_relaxed)) {
            opt_in_check(cudaFuncSetAttribute(i8p_screen_kernel<NC>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              kScreenSmem),
                         "i8p screen");
            opt_in_check(cudaFuncSetAttribute(i8p_screen_kernel<kCols>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              kScreenSmem),
                         "i8p screen");
            opt_in_check(cudaFuncSetAttribute(i8p_exact_kernel<NC>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              kExactSmem),
                         "i8p exact");
            int sms = 0, a = 0, e = 0, b = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, i8p_screen_kernel<kCols>, kTcNT, kScreenSmem);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&e, i8p_exact_kernel<NC>, kTcNT, kExactSmem);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, i8p_rows_kernel<NC>, NT, 0);
            g[dev][0] = (sms > 0 ? sms : 1) * (a > 0 ? a : 1);
            g[dev][1] = (sms > 0 ? sms : 1) * (e > 0 ? e : 1);
            g[dev][2] = (sms > 0 ? sms : 1) * (b > 0 ? b : 1);
            set[dev].store(true, std::memory_order_release);
        }
    }
    screen = g[dev][0];
    exact = g[dev][1];
    rows = g[dev][2];
}

#else
// Flush one warp's disjoint chunk of rows' maximum lower edges into the histogram (lane j holds column j's).
template <int NC>
__device__ __forceinline__ void emit_max(float (&lmax)[NC], const int* bad, int lane, VScratch* vs) {
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (lane == j && !bad[j] && lmax[j] > __int_as_float(0xff800000)) {
            const float m = fminf(fmaxf(lmax[j], -1000.0f), 1000.0f);
            const int bin = min(VHIST - 1, max(0, (int) floorf(m * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[j][bin], 1u);
        }
        lmax[j] = __int_as_float(0xff800000);
    }
}

// Every row's upper edge into y; each warp flushes disjoint row-chunk maximum lower edges to the histogram, and the last
// block turns the histogram into the columns' thresholds: the lower edge of the bin holding the K-th largest chunk
// maximum, at or below the K-th largest lower edge and so at or below the K-th largest exact logit.  Warps and chunks
// hold disjoint rows, so their maxima are K distinct rows' edges.
template <int NC>
__global__ void __launch_bounds__(NT) i8p_screen_kernel(const uint8_t* __restrict__ w, const float* __restrict__ sw,
                                                    const int8_t* x, const float* xs, float* __restrict__ y, int n_out,
                                                    int ld, const int* __restrict__ k, VScratch* __restrict__ vs) {
    __shared__ __align__(16) int4 sx[kCols][2][i8p::kBlocks];
    __shared__ int off[kCols][2];   // the sum's offsets of the lower and the upper edge: -128 sum x + 3 sum_{x<0|x>0} x
    __shared__ float sa[kCols];
    __shared__ int bad[kCols];
    __shared__ bool last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = __ldg(k);   // set before the launch
    const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
    i8p::Block cur[2], nxt[2];
    if (keep != 0 && row0 < n_out) load_row<false, true>(w, row0, lane, cur);   // constant
    pdl_wait();
    if (keep == 0) return;   // the exact pass takes every row
    load_x<NC>(x, sx);
    if (tid < NC) {
        sa[tid] = xs[tid];
        bad[tid] = (__float_as_uint(sa[tid]) & 0x7f800000u) == 0x7f800000u;   // not finite: every row exact
    }
    __syncthreads();
    // the column sums: a warp a column, lane L its blocks L and L + 32 (|x| <= 127)
    for (int j = warp; j < NC; j += WPB) {
        int sum = 0, sabs = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int4 v = sx[j][h][lane + 32 * i];
                const int vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sum = __dp4a(vv[c], 0x01010101, sum);
                    sabs = __dp4a((int) __vabs4((unsigned) vv[c]), 0x01010101, sabs);
                }
            }
        sum = __reduce_add_sync(0xffffffffu, sum);
        sabs = __reduce_add_sync(0xffffffffu, sabs);
        if (lane == 0) {   // sum_{x<0} x = (sum - sum |x|) / 2, sum_{x>0} x = (sum + sum |x|) / 2: both exact
            off[j][0] = -128 * sum + 3 * ((sum - sabs) / 2);
            off[j][1] = -128 * sum + 3 * ((sum + sabs) / 2);
        }
    }
    __syncthreads();
    const int chunk = max(1, n_out / VTARGET);
    int sub_cnt = 0;
    float lmax[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) lmax[j] = __int_as_float(0xff800000);
    const int lo = lane < NC ? off[lane][0] : 0, hi = lane < NC ? off[lane][1] : 0;
    const float sal = lane < NC ? sa[lane] : 0.0f;
    for (int row = row0; row < n_out; row += stride) {
        if (row + stride < n_out) load_row<false, true>(w, row + stride, lane, nxt);
        uint32_t h[2][8];
        i8p::hi6(cur[0], h[0]);
        i8p::hi6(cur[1], h[1]);
        int c = 0;   // lane j: column j's sum of (u >> 2) x
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            int v = dot_block(h[0], sx[j][0][lane], sx[j][1][lane], 0);
            v = dot_block(h[1], sx[j][0][lane + 32], sx[j][1][lane + 32], v);
            v = __reduce_add_sync(0xffffffffu, v);
            if (lane == j) c = v;
        }
        if (lane < NC) {
            const float swr = __ldg(sw + row);
            y[(size_t) lane * ld + row] = i8_value(4 * c + hi, sal, swr);
            const float l = i8_value(4 * c + lo, sal, swr);
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j) lmax[j] = fmaxf(lmax[j], l);
        }
        cur[0] = nxt[0];
        cur[1] = nxt[1];
        if (++sub_cnt == chunk) {
            emit_max<NC>(lmax, bad, lane, vs);
            sub_cnt = 0;
        }
    }
    if (sub_cnt > 0) emit_max<NC>(lmax, bad, lane, vs);
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const unsigned want = (unsigned) min(max(keep, 1), kI8pKeepMax);
    for (int c = warp; c < NC; c += WPB) {
        unsigned v[VHIST / 32], tot[VHIST / 32];   // lane l of row i: bin 32 i + l
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int rw = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (rw < 0) {
                if (run + tot[i] >= want) { rw = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (rw >= 0) {
            unsigned suf = row_v;   // this bin's count and those of the bins above it in the row
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
            bin = rw * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)   // fewer than K maxima, the lowest bin, or a column without a finite scale: every row
            vs->thr[c] = bin > 0 && !bad[c] ? (float) (bin - VHIST / 2) / VBIN : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done = 0u;
}

// One resident wave of each kernel: the screen's for eight columns at every column count (its blocks, so its
// thresholds, do not depend on the window's width), the exact pass's for its own column count.
template <int NC>
void grids(int& screen, int& rows) {
    static std::atomic<bool> set[64];
    static int g[64][2];
    const int dev = opt_in_device("i8p head");
    if (!set[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!set[dev].load(std::memory_order_relaxed)) {
            int sms = 0, a = 0, b = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, i8p_screen_kernel<kCols>, NT, 0);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, i8p_rows_kernel<NC>, NT, 0);
            g[dev][0] = (sms > 0 ? sms : 1) * (a > 0 ? a : 1);
            g[dev][1] = (sms > 0 ? sms : 1) * (b > 0 ? b : 1);
            set[dev].store(true, std::memory_order_release);
        }
    }
    screen = g[dev][0];
    rows = g[dev][1];
}

#endif

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Act {
    const int8_t* codes;
    const float* scales;
};
Act act_of(const void* x_key, int n_in, int ncols) {
    const void* p = w8a8_act(x_key, n_in, ncols);
    return Act{static_cast<const int8_t*>(p), basalt::prefill::i8::plane_scales(const_cast<void*>(p), ncols, n_in)};
}
const float* row_scales(const void* planes, int n_out) {
    return basalt::prefill::i8::plane_scales(const_cast<void*>(planes), n_out, i8p::kIn);
}

// the exact pass over n_rows rows (ids, or every row), or with k the screen and the listed rows
template <int NC>
void launch(const uint8_t* w, const float* sw, Act x, float* y, int n_rows, int ld, const int32_t* ids, const int* k,
            VScratch* vs, cudaStream_t s) {
#if BASALT_CUDA_CC >= 90
    int screen = 0, exact = 0, grid = 0;
    grids<NC>(screen, exact, grid);
    if (ids == nullptr && k == nullptr) {
        const int n_sb = n_rows / i8p::kSuperRows;
        const int eg = std::min(exact, std::max(n_sb, 1));
        launch_pdl(i8p_exact_kernel<NC>, dim3((unsigned) eg), dim3(kTcNT), kExactSmem, s, w, sw, x.codes, x.scales, y,
                   n_rows, ld);
        return;
    }
    if (k != nullptr)
        launch_pdl(i8p_screen_kernel<NC>, dim3((unsigned) screen), dim3(kTcNT), kScreenSmem, s, w, sw, x.codes, x.scales,
                   y, n_rows, ld, k, vs);
#else
    int screen = 0, grid = 0;
    grids<NC>(screen, grid);
    if (k != nullptr)
        launch_pdl(i8p_screen_kernel<NC>, dim3((unsigned) screen), dim3(NT), 0, s, w, sw, x.codes, x.scales, y, n_rows, ld, k, vs);
#endif
    if ((long long) grid * kListCap < n_rows) grid = (n_rows + kListCap - 1) / kListCap;
    const int per_block = (n_rows + grid - 1) / grid;
    grid = (n_rows + per_block - 1) / per_block;
    launch_pdl(i8p_rows_kernel<NC>, dim3((unsigned) grid), dim3(NT), 0, s, w, sw, x.codes, x.scales, y, n_rows, ld, ids,
               per_block, k, (const VScratch*) vs);
}

void launch_cols(const uint8_t* w, const float* sw, Act x, float* y, int n_rows, int ld, const int32_t* ids, int ncols,
                 const int* k, VScratch* vs, cudaStream_t s) {
    switch (ncols) {
        case 1: launch<1>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 2: launch<2>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 3: launch<3>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 4: launch<4>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 5: launch<5>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 6: launch<6>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        case 7: launch<7>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
        default: launch<8>(w, sw, x, y, n_rows, ld, ids, k, vs, s); break;
    }
}

// One block of NT threads per 32-row superblock: encodes the 32 rows into 64 KiB shared memory in 2-region row-major
// superblock order (i8p.cuh), then writes the superblock back in place.
__global__ void __launch_bounds__(NT, 1) i8p_pack_kernel(uint8_t* __restrict__ w) {
    extern __shared__ __align__(16) uint8_t sbuf[];
    const int tid = threadIdx.x;
    uint8_t* base = w + (size_t) blockIdx.x * i8p::kSuperBytes;
    for (int id = tid; id < i8p::kSuperRows * i8p::kBlocks; id += NT) {
        const int r = id / i8p::kBlocks, blk = id - r * i8p::kBlocks;
        const int kg = blk >> 4, kt_l = (blk >> 2) & 3, j = blk & 3;
        const uint4* src = reinterpret_cast<const uint4*>(base + (size_t) r * i8p::kRowBytes + 32 * blk);
        const uint4 a = src[0], b = src[1];
        const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        uint8_t u[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) u[k] = (uint8_t) ((v[k / 4] >> (8 * (k % 4))) & 0xffu) ^ 0x80u;
        uint32_t nib[4], top[2], low[2];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t x = 0;
#pragma unroll
            for (int m = 0; m < 4; ++m)
                x |= ((uint32_t) ((u[8 * p + m] >> 2) & 15u) | ((uint32_t) ((u[8 * p + 4 + m] >> 2) & 15u) << 4))
                     << (8 * m);
            nib[p] = x;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t t = 0, l = 0;
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t val = u[16 * h + 4 * k + m];
                    t |= (val >> 6) << (8 * m + 2 * k);
                    l |= (val & 3u) << (8 * m + 2 * k);
                }
            top[h] = t;
            low[h] = l;
        }
        const size_t hi_base = (size_t) kg * i8p::kSuperGroupHiBytes + (size_t) r * i8p::kGroupHiBytes +
                               (size_t) kt_l * i8p::kTileHiBytes;
        *reinterpret_cast<uint4*>(sbuf + hi_base + (size_t) j * 16) = make_uint4(nib[0], nib[1], nib[2], nib[3]);
        *reinterpret_cast<uint2*>(sbuf + hi_base + 64 + (size_t) j * 8) = make_uint2(top[0], top[1]);
        const size_t lo_base = i8p::kSuperLowOff + (size_t) kg * i8p::kSuperGroupLowBytes +
                               (size_t) r * i8p::kGroupLowBytes;
        *reinterpret_cast<uint2*>(sbuf + lo_base + (size_t) (blk & 15) * 8) = make_uint2(low[0], low[1]);
    }
    __syncthreads();
    uint4* dst = reinterpret_cast<uint4*>(base);
    const uint4* src = reinterpret_cast<const uint4*>(sbuf);
    for (int i = tid; i < i8p::kSuperBytes / 16; i += NT) dst[i] = src[i];
}

void need(bool ok, const char* who, int n_in, int n_out, int ncols) {
    if (!ok) {
        basalt::log::error("basalt", "%s: unsupported shape (n_in %d, n_out %d, ncols %d)", who, n_in, n_out, ncols);
        std::exit(1);
    }
}

}  // namespace

bool i8p_supported(int n_in) { return n_in == i8p::kIn; }

void i8p_pack(void* plane, int n_in, int64_t n, void* stream) {
    need(i8p_supported(n_in) && n >= 0 && n % i8p::kSuperRows == 0, "i8p_pack", n_in, (int) n, 0);
    if (n <= 0) return;
    static std::atomic<bool> set[64];
    const int dev = opt_in_device("i8p pack");
    if (!set[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!set[dev].load(std::memory_order_relaxed)) {
            opt_in_check(cudaFuncSetAttribute(i8p_pack_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              i8p::kSuperBytes),
                         "i8p pack");
            set[dev].store(true, std::memory_order_release);
        }
    }
    i8p_pack_kernel<<<(unsigned) (n / i8p::kSuperRows), NT, i8p::kSuperBytes, (cudaStream_t) stream>>>((uint8_t*) plane);
    check("i8p_pack");
}

void i8p_head(const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y, void* stream) {
    need(i8p_supported(n_in) && n_out > 0 && n_out % i8p::kSuperRows == 0 && ncols >= 1 && planes && y, "i8p_head",
         n_in, n_out, ncols);
    const Act x = act_of(x_key, n_in, ncols);
    if (ncols <= kCols)
        launch_cols((const uint8_t*) planes, row_scales(planes, n_out), x, y, n_out, n_out, nullptr, ncols, nullptr, nullptr,
                    (cudaStream_t) stream);
    else {   // a wider window on the int8 tensor cores: prefill/i8_gemm's product, its stages decoded from the planes
        const basalt::prefill::i8::Segment seg{planes, n_out, y, n_out, nullptr, true};
        basalt::prefill::i8::gemm_segmented(&seg, 1, n_in, w8a8_act(x_key, n_in, ncols), ncols,
                                            basalt::prefill::i8::Epilogue::Store, stream);
    }
    check("i8p_head");
}

void i8p_head_slice(const void* planes, int n_in, int n_out, int n_rows, const void* x_key, int ncols, float* y,
                    int ld_y, void* stream) {
    need(i8p_supported(n_in) && n_out > 0 && n_out % i8p::kSuperRows == 0 && n_rows > 0 &&
             n_rows % i8p::kSuperRows == 0 && n_rows <= n_out && ld_y >= n_rows && ncols >= 1 && planes && y,
         "i8p_head_slice", n_in, n_rows, ncols);
    const Act x = act_of(x_key, n_in, ncols);
    const float* sw = row_scales(planes, n_out);
    if (ncols <= kCols)
        launch_cols((const uint8_t*) planes, sw, x, y, n_rows, ld_y, nullptr, ncols, nullptr, nullptr,
                    (cudaStream_t) stream);
    else {
        const basalt::prefill::i8::Segment seg{planes, n_rows, y, ld_y, sw, true};
        basalt::prefill::i8::gemm_segmented(&seg, 1, n_in, w8a8_act(x_key, n_in, ncols), ncols,
                                            basalt::prefill::i8::Epilogue::Store, stream);
    }
    check("i8p_head_slice");
}

void i8p_head_rows(const void* planes, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_key, int ncols,
                   float* y, void* stream) {
    need(i8p_supported(n_in) && n_out > 0 && n_out % i8p::kSuperRows == 0 && n_rows > 0 && ncols >= 1 && planes && ids && y,
         "i8p_head_rows", n_in, n_out, ncols);
    const Act x = act_of(x_key, n_in, ncols);
    const uint8_t* w = (const uint8_t*) planes;
    const float* sw = row_scales(planes, n_out);
    for (int off = 0; off < ncols; off += kCols) {
        const int nc = std::min(kCols, ncols - off);
        const Act slice{x.codes + (size_t) off * (size_t) n_in, x.scales + off};
        launch_cols(w, sw, slice, y + (size_t) off * (size_t) n_rows, n_rows, n_rows, ids, nc, nullptr, nullptr,
                    (cudaStream_t) stream);
    }
    check("i8p_head_rows");
}

size_t i8p_vhead_scratch_bytes() { return sizeof(VScratch); }
int i8p_vhead_columns() { return kCols; }

void i8p_vhead(const void* planes, int n_in, int n_out, const void* x_key, int ncols, float* y, const int* k,
               void* scratch, void* stream) {
    need(i8p_supported(n_in) && n_out > 0 && n_out % i8p::kSuperRows == 0 && ncols >= 1 && ncols <= kCols && planes && y &&
             k && scratch,
         "i8p_vhead", n_in, n_out, ncols);
    launch_cols((const uint8_t*) planes, row_scales(planes, n_out), act_of(x_key, n_in, ncols), y, n_out, n_out, nullptr,
                ncols, k, (VScratch*) scratch, (cudaStream_t) stream);
    check("i8p_vhead");
}

void i8p_vhead_slice(const void* planes, int n_in, int n_out, int n_rows, const void* x_key, int ncols, float* y,
                     int ld_y, const int* k, void* scratch, void* stream) {
    need(i8p_supported(n_in) && n_out > 0 && n_out % i8p::kSuperRows == 0 && n_rows > 0 &&
             n_rows % i8p::kSuperRows == 0 && n_rows <= n_out && ld_y >= n_rows && ncols >= 1 && ncols <= kCols &&
             planes && y && k && scratch,
         "i8p_vhead_slice", n_in, n_rows, ncols);
    launch_cols((const uint8_t*) planes, row_scales(planes, n_out), act_of(x_key, n_in, ncols), y, n_rows, ld_y, nullptr,
                ncols, k, (VScratch*) scratch, (cudaStream_t) stream);
    check("i8p_vhead_slice");
}

}  // namespace basalt::kernels
