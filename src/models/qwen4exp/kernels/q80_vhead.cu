// src/models/qwen4exp/kernels/q80_vhead.cu - see include/basalt/models/qwen4exp/kernels/q80_vhead.hpp.
//
// Built with --use_fast_math like native_mmvq.cu, whose Q8_0 x q8_1 dot the exact rows repeat.
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/backend/cuda/turing/turing_warp_reduce.cuh"
#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q80p.cuh"
#include "smem_opt_in.cuh"
#include "basalt/kernels/q80p_dot.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int WARP = 32, WPB = 8;
constexpr int VHIST = 1024;        // bins per column of the disjoint-chunk maximum histogram
constexpr float VBIN = 8.0f;       // bins per logit unit, centred on zero
constexpr int VTARGET = 2048;      // target disjoint warp-chunk maxima in the histogram (independent of SM count)
constexpr int kListCap = 1024;     // rows per block of the exact pass

struct Q80Block {
    half d;
    int8_t qs[32];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q80Block) == 34 && sizeof(Q81Block) == 36);

struct VScratch {   // the screen's last block clears the histogram and the counter for the next call
    unsigned hist[8][VHIST];
    float thr[8];
    unsigned done;
    unsigned lcnt[8], ldone;   // q80p_vhead_list's counts and arrivals, cleared by its last block
    unsigned fail;             // the share's input did not come (q80p_vhead_fetch), read by q80p_vhead_list
};

// The split's link (host memory both cards map, q80p_vhead_link_words words): the window's number (written by the
// host), then each card's words, a 64-byte line each, carrying the number of the window they belong to.
constexpr int kLinkSeq = 0;             // the host: this window
constexpr int kLinkIn = 16;             // CUDA0: the window whose input is in the input block
constexpr int kLinkPub = 32;            // CUDA0: the window whose thresholds follow (words 36..43)
constexpr int kLinkDone = 48;           // the peer: the window whose list is in the list block (bit 31: it gave up)
constexpr int kLinkErr = 56;            // CUDA0: the window whose share did not answer
constexpr int kLinkWords = 64;
constexpr unsigned kLinkFail = 0x80000000u;
constexpr unsigned long long kPubWaitNs = 2000000ull;     // a share waits this long for CUDA0's thresholds
constexpr unsigned long long kLinkWaitNs = 200000000ull;  // either card waits this long for the other's input or list

// The host sets the sequence before launch and leaves it unchanged until both streams drain.
// Poll independently of that read and acquire the payload only after the matching signal.
__device__ __forceinline__ unsigned link_seq(const unsigned* link) {
    return doorbell_load_relaxed(link + kLinkSeq);
}

__device__ __forceinline__ unsigned long long dm_now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// q80p_vhead_list's host block: the columns' counts, then per column n_out (row, logit bits) pairs
constexpr int kListHead = 16;   // words before the pairs
__host__ __device__ inline size_t list_bytes(int n_out) { return (size_t) kListHead * 4 + (size_t) 8 * n_out * 8; }

// The warp's sums of v[0..M) (M a power of two, 2..16), scattered: lane L ends with the sum of v[(L / (32 / M)) % M].
// Each step trades half of the values with the lane `mask` away and keeps the half its bit selects.
template <int M>
__device__ __forceinline__ float sum_scatter(float (&v)[M], int lane) {
#pragma unroll
    for (int h = M / 2; h >= 1; h /= 2) {
        const int mask = 32 * h / M;
        const bool up = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < h; ++i) {
            const float send = up ? v[i] : v[i + h];
            v[i] = (up ? v[i + h] : v[i]) + __shfl_xor_sync(0xffffffff, send, mask);
        }
    }
    float r = v[0];
#pragma unroll
    for (int mask = 16 / M; mask >= 1; mask /= 2) r += __shfl_xor_sync(0xffffffff, r, mask);
    return r;
}

// ---- the layout

// One block of NB threads per row: the row is read whole, then written back in the other layout.
template <int NB>
__global__ void __launch_bounds__(NB) q80p_pack_kernel(uint8_t* __restrict__ w) {
    uint8_t* row = w + (size_t) blockIdx.x * q80p::row_bytes(NB);
    const int b = threadIdx.x;
    const Q80Block* src = reinterpret_cast<const Q80Block*>(row) + b;
    const uint16_t d = *reinterpret_cast<const uint16_t*>(&src->d);
    uint8_t u[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) u[i] = (uint8_t) src->qs[i] ^ 0x80u;
    __syncthreads();
    uint32_t nib[4], top[2], low[2];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t x = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            x |= ((uint32_t) ((u[8 * p + j] >> 2) & 15u) | ((uint32_t) ((u[8 * p + 4 + j] >> 2) & 15u) << 4)) << (8 * j);
        nib[p] = x;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t t = 0, l = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t v = u[16 * h + 4 * k + j];
                t |= (v >> 6) << (8 * j + 2 * k);
                l |= (v & 3u) << (8 * j + 2 * k);
            }
        top[h] = t;
        low[h] = l;
    }
    reinterpret_cast<uint16_t*>(row + q80p::kScales)[b] = d;
    reinterpret_cast<uint4*>(row + q80p::nib_at(NB))[b] = make_uint4(nib[0], nib[1], nib[2], nib[3]);
    reinterpret_cast<uint2*>(row + q80p::top_at(NB))[b] = make_uint2(top[0], top[1]);
    reinterpret_cast<uint2*>(row + q80p::low_at(NB))[b] = make_uint2(low[0], low[1]);
}

template <int NB>
__global__ void __launch_bounds__(NB) q80p_unpack_kernel(uint8_t* __restrict__ w) {
    uint8_t* row = w + (size_t) blockIdx.x * q80p::row_bytes(NB);
    const int b = threadIdx.x;
    int8_t q[32];
    float d;
    q80p::block_codes<NB>(row, b, q, d);
    const uint16_t dh = reinterpret_cast<const uint16_t*>(row + q80p::kScales)[b];
    __syncthreads();
    Q80Block* dst = reinterpret_cast<Q80Block*>(row) + b;
    *reinterpret_cast<uint16_t*>(&dst->d) = dh;
#pragma unroll
    for (int i = 0; i < 32; ++i) dst->qs[i] = q[i];
}

template <int NB>
__device__ __forceinline__ void load_xe(const Q81Block* __restrict__ x, int ncols, int4* __restrict__ xe) {
    for (int i = threadIdx.x; i < ncols * NB * 4; i += blockDim.x) {
        const Q81Block* blk = x + i / 4;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (i % 4);
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int4(__ldg(q8), __ldg(q8 + 1), __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))), 0);
    }
}

// The exact pass.  Every row and column (k null or 0): one resident wave walks the rows, a warp per row, the next row
// loaded while this one is computed.  Otherwise a slice of rows per block: the (row, column) pairs whose upper bound in
// y reaches the column's threshold, a warp per listed row.
template <int NB, int NC>
__global__ void __launch_bounds__(WPB * WARP) q80p_rows_kernel(const uint8_t* __restrict__ w,
                                                               const Q81Block* __restrict__ x, float* __restrict__ y,
                                                               int n_out, int n_scr, int per_block,
                                                               const int* __restrict__ k,
                                                               const VScratch* __restrict__ vs) {
    extern __shared__ __align__(16) int4 xe[];
    __shared__ uint32_t list[kListCap];
    __shared__ int cnt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = blockIdx.x * per_block, r1 = min(n_scr, r0 + per_block);   // the listed rows: the screened ones
    const int keep = k != nullptr ? __ldg(k) : 0;   // set before the launch
    constexpr size_t RB = q80p::row_bytes(NB);
    q80p::BlockRow<NB> cur, nxt;
    if (keep == 0) {
        const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
        if (row0 < n_out) q80p::row_load<false, NB>(w + (size_t) row0 * RB, lane, cur);   // weights: before the wait
        pdl_wait();
        load_xe<NB>(x, NC, xe);
        __syncthreads();
        for (int row = row0; row < n_out; row += stride) {
            if (row + stride < n_out) q80p::row_load<false, NB>(w + (size_t) (row + stride) * RB, lane, nxt);
            float v[NC];
            q80p::row_dot<NB, NC>(cur, xe, lane, v);
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j) y[(size_t) j * n_out + row] = v[j];
            cur = nxt;
        }
        return;
    }
    pdl_wait();
    load_xe<NB>(x, NC, xe);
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
                if (!(__ldcg(y + (size_t) j * n_out + r0 + i) < thr[j])) m |= 1u << j;   // NaN: scored
            if (m != 0u) list[atomicAdd(&cnt, 1)] = (uint32_t) i | m << 16;
        }
    }
    __syncthreads();
    const int n = cnt;
    if (warp < n) q80p::row_load<false, NB>(w + (size_t) (r0 + (int) (list[warp] & 0xffffu)) * RB, lane, cur);
    for (int i = warp; i < n; i += WPB) {
        if (i + WPB < n) q80p::row_load<false, NB>(w + (size_t) (r0 + (int) (list[i + WPB] & 0xffffu)) * RB, lane, nxt);
        float v[NC];
        q80p::row_dot<NB, NC>(cur, xe, lane, v);
        const uint32_t e = list[i];
        const int r = r0 + (int) (e & 0xffffu);
#pragma unroll
        for (int j = 0; j < NC; ++j)
            if (lane == j && ((e >> (16 + j)) & 1u)) y[(size_t) j * n_out + r] = v[j];
        cur = nxt;
    }
}

// The exact pass over a wide window (more columns than q80p_rows_kernel takes), the head read once.  A block decodes MT
// tiles of 16 rows into shared memory (int8, a padded row stride), then a warp takes a group of 8 columns: per stream
// (blocks s, s + 32, ...) and per tile one int8 MMA gives the block's 16 x 8 exact sums, and the float terms, the streams
// and the tree over them are row_dot's, built in registers (the streams in the order of the tree, so a few partial sums
// stay live).  The MMA's k slots hold a quarter of the block for each lane group t: slot 4t.. the values 8t..8t+3 and slot
// 16 + 4t.. the values 8t+4..8t+7, on both sides, so a fragment is two aligned 8-byte reads of a decoded row and of a
// column's codes.  The tiles of a warp share a column group's fragments.
constexpr int kWideWarps = 8;
constexpr int kWideFrom = 6;   // q80p_mmvq runs windows of this many columns or more on the wide pass (the same bits)
template <int NB>
constexpr int kTileStride = 32 * NB + 32;   // bytes of a decoded row: padded so a half warp's 8-byte reads hit 32 banks
template <int NB, int MT>
constexpr size_t kWideSmem = (size_t) MT * 16 * (kTileStride<NB> + 4 * NB);   // the rows' codes, then their scales

__device__ __forceinline__ void mma_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    int d_lo[2] = {0, 0};
    int d_hi[2] = {0, 0};
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d_lo[0]), "+r"(d_lo[1]) : "r"(a0), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d_hi[0]), "+r"(d_hi[1]) : "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d_lo[0]), "+r"(d_lo[1]) : "r"(a2), "r"(b1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(d_hi[0]), "+r"(d_hi[1]) : "r"(a3), "r"(b1));
    d[0] = d_lo[0]; d[1] = d_lo[1]; d[2] = d_hi[0]; d[3] = d_hi[1];
#endif
}

// x is the launch before's output: plain loads (no __restrict__, no __ldg), so none moves above pdl_wait.
template <int NB, int MT>
__global__ void __launch_bounds__(kWideWarps * WARP, 2 / MT) q80p_wide_kernel(const uint8_t* __restrict__ w,
                                                                              const Q81Block* x,
                                                                              float* __restrict__ y, int n_out, int ncols) {
    extern __shared__ __align__(16) uint8_t sm[];
    constexpr int ROWS = MT * 16, NT = kWideWarps * WARP;
    constexpr size_t RB = q80p::row_bytes(NB);
    float* const dw = reinterpret_cast<float*>(sm + (size_t) ROWS * kTileStride<NB>);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int ngroups = (ncols + 7) / 8;
    bool waited = false;
    for (int rb = blockIdx.x * ROWS; rb < n_out; rb += gridDim.x * ROWS) {
        __syncthreads();   // the previous rows' reads are done
        for (int it = tid; it < ROWS * NB; it += NT) {
            const int r = it / NB, b = it % NB;
            const uint8_t* rp = w + (size_t) min(rb + r, n_out - 1) * RB;
            const uint4 nib = __ldg(reinterpret_cast<const uint4*>(rp + q80p::nib_at(NB)) + b);
            const uint2 tp = __ldg(reinterpret_cast<const uint2*>(rp + q80p::top_at(NB)) + b);
            const uint2 lw = __ldg(reinterpret_cast<const uint2*>(rp + q80p::low_at(NB)) + b);
            const uint32_t n4[4] = {nib.x, nib.y, nib.z, nib.w}, t2[2] = {tp.x, tp.y}, l2[2] = {lw.x, lw.y};
            int v[8];
#pragma unroll
            for (int p = 0; p < 4; ++p) q80p::codes(n4[p], t2[p >> 1], l2[p >> 1], p, v[2 * p], v[2 * p + 1]);
            uint4* dst = reinterpret_cast<uint4*>(sm + (size_t) r * kTileStride<NB> + 32 * b);
            dst[0] = make_uint4((uint32_t) v[0], (uint32_t) v[1], (uint32_t) v[2], (uint32_t) v[3]);
            dst[1] = make_uint4((uint32_t) v[4], (uint32_t) v[5], (uint32_t) v[6], (uint32_t) v[7]);
            dw[r * NB + b] = __half2float(__ldg(reinterpret_cast<const half*>(rp + q80p::kScales) + b));
        }
        if (!waited) {   // the weights are constant: decoded before the wait
            pdl_wait();
            waited = true;
        }
        __syncthreads();
        for (int cg = warp; cg < ngroups; cg += kWideWarps) {
            const int nc = min(8, ncols - cg * 8);
            const Q81Block* xg = x + (size_t) cg * 8 * NB;
            const bool okb = g < nc, ok0 = 2 * t < nc, ok1 = 2 * t + 1 < nc;
            float stack[5][MT][4];
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                const int s = (k & 1) << 4 | (k & 2) << 2 | (k & 4) | (k & 8) >> 2 | (k & 16) >> 4;   // the stream: k's bits reversed
                float acc[MT][4];
#pragma unroll
                for (int bi = 0; s + 32 * bi < NB; ++bi) {
                    const int b = s + 32 * bi;
                    uint32_t b0 = 0, b1 = 0;
                    if (okb) {
                        const int* q = reinterpret_cast<const int*>(xg[(size_t) g * NB + b].qs);
                        b0 = (uint32_t) q[2 * t];
                        b1 = (uint32_t) q[2 * t + 1];
                    }
                    const float dx0 = ok0 ? __low2float(xg[(size_t) (2 * t) * NB + b].ds) : 0.0f;
                    const float dx1 = ok1 ? __low2float(xg[(size_t) (2 * t + 1) * NB + b].ds) : 0.0f;
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const uint8_t* ra = sm + (size_t) (16 * m + g) * kTileStride<NB> + 32 * b + 8 * t;
                        const uint2 lo = *reinterpret_cast<const uint2*>(ra);
                        const uint2 hi = *reinterpret_cast<const uint2*>(ra + 8 * kTileStride<NB>);
                        int d[4];
                        mma_s8(d, lo.x, hi.x, lo.y, hi.y, b0, b1);
                        const float w0 = dw[(16 * m + g) * NB + b], w1 = dw[(16 * m + g + 8) * NB + b];
                        const float dd[4] = {__fmul_rn(w0, dx0), __fmul_rn(w0, dx1), __fmul_rn(w1, dx0), __fmul_rn(w1, dx1)};
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            acc[m][e] = bi == 0 ? __fmul_rn(dd[e], __int2float_rn(d[e]))
                                                : __fmaf_rn(dd[e], __int2float_rn(d[e]), acc[m][e]);
                    }
                }
                // the tree: the streams arrive in bit-reversed order, so a pair of equal-size groups is added as soon as
                // both are there (the sums of the shuffle tree: xor 16, 8, 4, 2, 1)
#pragma unroll
                for (int m = 0; m < MT; ++m)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        float v = acc[m][e];
#pragma unroll
                        for (int lvl = 0; lvl < 5; ++lvl) {
                            if ((k >> lvl) & 1) v = stack[lvl][m][e] + v;
                            else { stack[lvl][m][e] = v; break; }
                        }
                        if (k == 31) {
                            const int col = cg * 8 + 2 * t + (e & 1), row = rb + 16 * m + g + 8 * (e >> 1);
                            if (2 * t + (e & 1) < nc && row < n_out) y[(size_t) col * n_out + row] = v;
                        }
                    }
            }
        }
    }
}

template <int NB, int MT>
void launch_wide_tiles(const void* w, const void* x, float* y, int n_out, int ncols, cudaStream_t s) {
    static std::atomic<bool> set[64];
    static int grid[64];
    const int dev = opt_in_device("q80p wide");
    if (!set[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!set[dev].load(std::memory_order_relaxed)) {
            opt_in_check(cudaFuncSetAttribute(q80p_wide_kernel<NB, MT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              (int) kWideSmem<NB, MT>), "q80p wide");
            int sms = 0, b = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, q80p_wide_kernel<NB, MT>, kWideWarps * WARP, kWideSmem<NB, MT>);
            grid[dev] = (sms > 0 ? sms : 1) * (b > 0 ? b : 1);
            set[dev].store(true, std::memory_order_release);
        }
    }
    constexpr int ROWS = MT * 16;
    const int g = std::min(grid[dev], (n_out + ROWS - 1) / ROWS);
    launch_pdl(q80p_wide_kernel<NB, MT>, dim3((unsigned) g), dim3(kWideWarps * WARP), kWideSmem<NB, MT>, s, (const uint8_t*) w,
               (const Q81Block*) x, y, n_out, ncols);
}

// A single column group uses one compute warp. Give it one row tile so another block can load while
// that warp reduces. With more column groups, share the activation fragments across two tiles.
template <int NB>
void launch_wide(const void* w, const void* x, float* y, int n_out, int ncols, cudaStream_t s) {
    if (ncols <= 8) launch_wide_tiles<NB, 1>(w, x, y, n_out, ncols, s);
    else launch_wide_tiles<NB, 2>(w, x, y, n_out, ncols, s);
}

// ---- the screen
#include "q80_screen.cuh"

// ---- a share on another card

// the input block: the q8_1 columns, then the list length at the next 16-byte boundary
__host__ __device__ inline size_t input_k_offset(int n_in, int ncols) {
    return ((size_t) ncols * (n_in / 32) * sizeof(Q81Block) + 15) / 16 * 16;
}

// CUDA0: the head's input and its list length into the input block, then the window they belong to.
__global__ void __launch_bounds__(256) q80p_post_kernel(const uint4* __restrict__ x, int n16, const int* __restrict__ k,
                                                        uint4* in, int ko, unsigned* link) {
    for (int i = threadIdx.x; i < n16; i += blockDim.x) in[i] = __ldg(x + i);
    if (threadIdx.x == 0) *(volatile int*) ((uint8_t*) in + ko) = __ldg(k);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) doorbell_store_release(link + kLinkIn, link_seq(link));
}

// The share: this window's input from the input block into x and k (its own memory), once CUDA0 posted it; an input
// that does not come in kLinkWaitNs leaves the share's list empty and marked (k 0, fail).
__global__ void __launch_bounds__(256) q80p_fetch_kernel(const uint4* in, int n16, int ko, const unsigned* link,
                                                         uint4* __restrict__ x, int* __restrict__ k,
                                                         VScratch* __restrict__ vs) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const unsigned want = link_seq(link);
        unsigned long long t0 = 0;
        bool got = false;
        for (unsigned i = 0;; ++i) {
            if (doorbell_load_relaxed(link + kLinkIn) == want) {
                fence_acquire_system();
                got = true;
                break;
            }
            if ((i & 63u) == 0u) {
                const unsigned long long t = dm_now_ns();
                if (t0 == 0) t0 = t;
                else if (t - t0 > kLinkWaitNs) break;
            }
            __nanosleep(32);
        }
        ok = got;
        if (!got) { *k = 0; vs->fail = 1u; }
    }
    __syncthreads();
    if (!ok) return;
    for (int i = threadIdx.x; i < n16; i += blockDim.x) x[i] = __ldcv(in + i);
    if (threadIdx.x == 0) *k = *(const volatile int*) ((const uint8_t*) in + ko);
}

// Every entry at or above its column's threshold (after the exact pass: the scored rows whose logit reaches it), as
// (row, logit bits) into the host block; the last block writes the counts and the thresholds and clears its counters.
template <int NC>
__global__ void __launch_bounds__(256) q80p_list_kernel(const float* __restrict__ y, int n_out, const int* __restrict__ k,
                                                        VScratch* __restrict__ vs, unsigned* __restrict__ list,
                                                        unsigned* link) {
    __shared__ float thr[NC];
    __shared__ bool last;
    const int keep = __ldg(k);
    if (threadIdx.x < NC) thr[threadIdx.x] = __ldcg(&vs->thr[threadIdx.x]);
    __syncthreads();
    if (keep != 0) {
        uint2* pairs = reinterpret_cast<uint2*>(list + kListHead);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < NC * n_out; i += gridDim.x * blockDim.x) {
            const int j = i / n_out;
            const float v = __ldcg(y + i);
            if (!(v < thr[j])) {   // NaN: listed, as the exact pass scores it
                const unsigned p = atomicAdd(&vs->lcnt[j], 1u);
                pairs[(size_t) j * n_out + p] = make_uint2((unsigned) (i - j * n_out), __float_as_uint(v));
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicInc(&vs->ldone, gridDim.x - 1) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < 8) {
        const unsigned c = keep != 0 && threadIdx.x < NC ? __ldcg(&vs->lcnt[threadIdx.x]) : 0u;
        *(volatile unsigned*) (list + threadIdx.x) = c;
        *(volatile unsigned*) (list + 8 + threadIdx.x) = threadIdx.x < NC ? __float_as_uint(thr[threadIdx.x]) : 0u;
        vs->lcnt[threadIdx.x] = 0u;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {   // the list is complete: the window it belongs to
        doorbell_store_release(link + kLinkDone, link_seq(link) | (vs->fail != 0u ? kLinkFail : 0u));
        vs->fail = 0u;
    }
}

// The share's listed entries (exact logits) into y at row first + row, once its list of this window is in: a warp a
// column, each lane reading its first pair with the count, so a short list costs one round trip over the link.  A list
// that does not come in kLinkWaitNs (or comes without its input) marks the window in the link's error word.
__global__ void __launch_bounds__(256) q80p_merge_kernel(float* __restrict__ y, int n_out, int first, int ncols,
                                                         int list_rows, const int* __restrict__ k, const unsigned* list,
                                                         unsigned* link) {
    __shared__ int ok;
    const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (__ldg(k) == 0) return;
    if (threadIdx.x == 0) {
        const unsigned want = link_seq(link);
        unsigned long long t0 = 0;
        unsigned d = 0;
        for (unsigned i = 0;; ++i) {
            d = doorbell_load_relaxed(link + kLinkDone);
            if ((d & ~kLinkFail) == want) {
                fence_acquire_system();
                break;
            }
            if ((i & 63u) == 0u) {
                const unsigned long long t = dm_now_ns();
                if (t0 == 0) t0 = t;
                else if (t - t0 > kLinkWaitNs) { d = kLinkFail; break; }
            }
            __nanosleep(32);
        }
        ok = (d & kLinkFail) == 0u;
        if (!ok) doorbell_store_release(link + kLinkErr, want);
    }
    __syncthreads();
    if (!ok || j >= ncols) return;
    const uint2* pairs = reinterpret_cast<const uint2*>(list + kListHead) + (size_t) j * list_rows;
    const unsigned n0 = lane == 0 ? __ldcv(list + j) : 0u;
    const uint2 e0 = lane < list_rows ? __ldcv(pairs + lane) : make_uint2(0u, 0u);
    const unsigned n = __shfl_sync(0xffffffffu, n0, 0);
    if ((unsigned) lane < n) y[(size_t) j * n_out + first + (int) e0.x] = __uint_as_float(e0.y);
    for (unsigned i = 32 + lane; i < n; i += 32) {
        const uint2 e = __ldcv(pairs + i);
        y[(size_t) j * n_out + first + (int) e.x] = __uint_as_float(e.y);
    }
}

// ---- launches

// One resident wave of each kernel: the screen's for eight columns at every column count (its blocks, so its thresholds,
// do not depend on the window's width), the exact pass's for its own column count.
template <int NB, int NC>
void grids(int& screen, int& rows) {
    static std::atomic<bool> set[64];
    static int g[64][2];
    const int dev = opt_in_device("q80p");
    if (!set[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!set[dev].load(std::memory_order_relaxed)) {
            int sms = 0, a = 0, b = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, q80p_screen_kernel<NB, 8>, WPB * WARP, 0);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, q80p_rows_kernel<NB, NC>, WPB * WARP,
                                                          (size_t) NC * NB * 4 * sizeof(int4));
            g[dev][0] = (sms > 0 ? sms : 1) * (a > 0 ? a : 1);
            g[dev][1] = (sms > 0 ? sms : 1) * (b > 0 ? b : 1);
            set[dev].store(true, std::memory_order_release);
        }
    }
    screen = g[dev][0];
    rows = g[dev][1];
}

template <int NB, int NC>
void launch(const void* w, const void* x, float* y, int n_out, int n_scr, const int* k, VScratch* vs, cudaStream_t s,
            unsigned* pub, const unsigned* sub) {
    int screen = 0, grid = 0;
    grids<NB, NC>(screen, grid);
    if (k != nullptr)
        launch_pdl(q80p_screen_kernel<NB, NC>, dim3((unsigned) screen), dim3(WPB * WARP), 0, s, (const uint8_t*) w,
                   (const Q81Block*) x, y, n_out, n_scr, k, vs, pub, sub);
    if ((long long) grid * kListCap < n_out) grid = (n_out + kListCap - 1) / kListCap;
    const int per_block = (n_out + grid - 1) / grid;
    grid = (n_out + per_block - 1) / per_block;
    launch_pdl(q80p_rows_kernel<NB, NC>, dim3((unsigned) grid), dim3(WPB * WARP), (size_t) NC * NB * 4 * sizeof(int4), s,
               (const uint8_t*) w, (const Q81Block*) x, y, n_out, n_scr, per_block, k, (const VScratch*) vs);
}

template <int NC>
void launch_list(const float* y, int n_out, const int* k, VScratch* vs, unsigned* list, unsigned* link, cudaStream_t s) {
    int sms = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    q80p_list_kernel<NC><<<(unsigned) std::max(sms, 1), 256, 0, s>>>(y, n_out, k, vs, list, link);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <int NB>
void launch_cols(const void* w, const void* x, float* y, int n_out, int n_scr, int ncols, const int* k, VScratch* vs,
                 cudaStream_t s, unsigned* pub, const unsigned* sub) {
    switch (ncols) {
        case 1: launch<NB, 1>(w, x, y, n_out, n_scr, k, vs, s, pub, sub); break;
        case 2: launch<NB, 2>(w, x, y, n_out, n_scr, k, vs, s, pub, sub); break;
        case 3: launch<NB, 3>(w, x, y, n_out, n_scr, k, vs, s, pub, sub); break;
        case 4: launch<NB, 4>(w, x, y, n_out, n_scr, k, vs, s, pub, sub); break;
        case 5: launch<NB, 5>(w, x, y, n_out, n_scr, k, vs, s, pub, sub); break;
        case 6: launch<NB, 6>(w, x, y, n_out, n_scr, k, vs, s, pub, sub); break;
        case 7: launch<NB, 7>(w, x, y, n_out, n_scr, k, vs, s, pub, sub); break;
        default: launch<NB, 8>(w, x, y, n_out, n_scr, k, vs, s, pub, sub); break;
    }
}

void dispatch(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, const int* k, void* scratch,
              void* stream, const char* who, int n_scr, unsigned* pub = nullptr, const unsigned* sub = nullptr) {
    if (!q80p_supported(n_in, ncols) || n_out <= 0 || !w || !x || !y || (k != nullptr && scratch == nullptr) ||
        n_scr <= 0 || n_scr > n_out) {
        basalt::log::error("basalt", "%s: unsupported shape (n_in %d, n_out %d, ncols %d)", who, n_in, n_out, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    VScratch* vs = (VScratch*) scratch;
    if (n_in == 2048) launch_cols<64>(w, x, y, n_out, n_scr, ncols, k, vs, s, pub, sub);
    else launch_cols<80>(w, x, y, n_out, n_scr, ncols, k, vs, s, pub, sub);
    check(who);
}

}  // namespace

bool q80p_supported(int n_in, int ncols) { return (n_in == 2560 || n_in == 2048) && ncols >= 1 && ncols <= 8; }

void q80p_pack(void* rows, int n_in, int64_t n, void* stream) {
    if (n <= 0) return;
    if (n_in == 2048) q80p_pack_kernel<64><<<(unsigned) n, 64, 0, (cudaStream_t) stream>>>((uint8_t*) rows);
    else q80p_pack_kernel<80><<<(unsigned) n, 80, 0, (cudaStream_t) stream>>>((uint8_t*) rows);
    check("q80p_pack");
}

void q80p_unpack(void* rows, int n_in, int64_t n, void* stream) {
    if (n <= 0) return;
    if (n_in == 2048) q80p_unpack_kernel<64><<<(unsigned) n, 64, 0, (cudaStream_t) stream>>>((uint8_t*) rows);
    else q80p_unpack_kernel<80><<<(unsigned) n, 80, 0, (cudaStream_t) stream>>>((uint8_t*) rows);
    check("q80p_unpack");
}

void q80p_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (ncols <= kWideFrom - 1) {
        dispatch(weights, x_q8_1, y, n_in, n_out, ncols, nullptr, nullptr, stream, "q80p_mmvq", n_out);
        return;
    }
    // a wider window: the wide pass, the head read once (the 8-column tiles' bits)
    if (!q80p_supported(n_in, 1) || n_out <= 0 || !weights || !x_q8_1 || !y) {
        basalt::log::error("basalt", "q80p_mmvq: unsupported shape (n_in %d, n_out %d, ncols %d)", n_in, n_out, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) launch_wide<64>(weights, x_q8_1, y, n_out, ncols, s);
    else launch_wide<80>(weights, x_q8_1, y, n_out, ncols, s);
    check("q80p_mmvq");
}

size_t q80p_vhead_scratch_bytes() { return sizeof(VScratch); }

void q80p_vhead(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, const int* k,
                void* scratch, void* stream, int n_screen, unsigned* link_pub, const unsigned* link_sub) {
    if (k == nullptr) {
        basalt::log::error("basalt", "q80p_vhead: no list length");
        std::exit(1);
    }
    dispatch(weights, x_q8_1, y, n_in, n_out, ncols, k, scratch, stream, "q80p_vhead", n_screen < 0 ? n_out : n_screen,
             link_pub, link_sub);
}

size_t q80p_vhead_list_bytes(int ncols, int n_out) { return ncols >= 1 && ncols <= 8 ? list_bytes(n_out) : 0; }
size_t q80p_vhead_link_bytes() { return (size_t) kLinkWords * 4; }
size_t q80p_vhead_input_bytes(int n_in, int ncols) { return input_k_offset(n_in, ncols) + 16; }

void q80p_vhead_post(const void* x_q8_1, int n_in, int ncols, const int* k, void* input, void* link, void* stream) {
    if (!q80p_supported(n_in, ncols) || !x_q8_1 || !k || !input || !link) {
        basalt::log::error("basalt", "q80p_vhead_post: unsupported shape (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    const int n16 = (int) ((size_t) ncols * (n_in / 32) * sizeof(Q81Block) / 16);
    q80p_post_kernel<<<1, 256, 0, (cudaStream_t) stream>>>((const uint4*) x_q8_1, n16, k, (uint4*) input,
                                                          (int) input_k_offset(n_in, ncols), (unsigned*) link);
    check("q80p_vhead_post");
}

void q80p_vhead_fetch(const void* input, const void* link, void* x_q8_1, int* k, int n_in, int ncols, void* scratch,
                      void* stream) {
    if (!q80p_supported(n_in, ncols) || !input || !link || !x_q8_1 || !k || !scratch) {
        basalt::log::error("basalt", "q80p_vhead_fetch: unsupported shape (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    const int n16 = (int) ((size_t) ncols * (n_in / 32) * sizeof(Q81Block) / 16);
    q80p_fetch_kernel<<<1, 256, 0, (cudaStream_t) stream>>>((const uint4*) input, n16, (int) input_k_offset(n_in, ncols),
                                                           (const unsigned*) link, (uint4*) x_q8_1, k,
                                                           (VScratch*) scratch);
    check("q80p_vhead_fetch");
}

template <int NB, int NC>
static void prepare_cols() {
    int screen = 0, rows = 0;
    grids<NB, NC>(screen, rows);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, q80p_screen_kernel<NB, NC>);
    cudaFuncGetAttributes(&fa, q80p_rows_kernel<NB, NC>);
    cudaFuncGetAttributes(&fa, q80p_list_kernel<NC>);
}

template <int NB>
static void prepare_width() {
    prepare_cols<NB, 1>(); prepare_cols<NB, 2>(); prepare_cols<NB, 3>(); prepare_cols<NB, 4>();
    prepare_cols<NB, 5>(); prepare_cols<NB, 6>(); prepare_cols<NB, 7>(); prepare_cols<NB, 8>();
}

void q80p_vhead_prepare() {
    prepare_width<80>();
    prepare_width<64>();
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, q80p_post_kernel);
    cudaFuncGetAttributes(&fa, q80p_fetch_kernel);
    cudaFuncGetAttributes(&fa, q80p_merge_kernel);
    check("q80p_vhead_prepare");
}

void q80p_vhead_begin(void* link) {
    auto* words = static_cast<unsigned*>(link);
    // Both streams have drained. Discard stale publications before reusing window one.
    if (words[kLinkSeq] == kLinkFail - 1) std::fill_n(words, kLinkWords, 0u);
    const unsigned next = words[kLinkSeq] + 1;
    std::atomic_ref<unsigned>(words[kLinkSeq]).store(next, std::memory_order_release);
}

bool q80p_vhead_link_failed(const void* link) {
    auto* words = static_cast<const unsigned*>(link);
    const unsigned error = std::atomic_ref<const unsigned>(words[kLinkErr]).load(std::memory_order_acquire);
    return error != 0u && error == words[kLinkSeq];
}

void q80p_vhead_list(const float* y, int n_out, int ncols, const int* k, void* scratch, void* list, void* link,
                     void* stream) {
    if (ncols < 1 || ncols > 8 || n_out <= 0 || !y || !k || !scratch || !list || !link) {
        basalt::log::error("basalt", "q80p_vhead_list: unsupported shape (n_out %d, ncols %d)", n_out, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    VScratch* vs = (VScratch*) scratch;
    unsigned* l = (unsigned*) list;
    switch (ncols) {
        case 1: launch_list<1>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 2: launch_list<2>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 3: launch_list<3>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 4: launch_list<4>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 5: launch_list<5>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 6: launch_list<6>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        case 7: launch_list<7>(y, n_out, k, vs, l, (unsigned*) link, s); break;
        default: launch_list<8>(y, n_out, k, vs, l, (unsigned*) link, s); break;
    }
    check("q80p_vhead_list");
}

void q80p_vhead_merge(float* y, int n_out, int first, int ncols, int list_rows, const int* k, const void* list,
                      void* link, void* stream) {
    if (ncols < 1 || ncols > 8 || first < 0 || first + list_rows > n_out || !y || !k || !list || !link) {
        basalt::log::error("basalt", "q80p_vhead_merge: unsupported shape (n_out %d, first %d, rows %d, ncols %d)", n_out,
                           first, list_rows, ncols);
        std::exit(1);
    }
    q80p_merge_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(y, n_out, first, ncols, list_rows, k, (const unsigned*) list,
                                                         (unsigned*) link);
    check("q80p_vhead_merge");
}

}  // namespace basalt::kernels
