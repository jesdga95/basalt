// src/kernels/cuda/q6k_vhead.cu - see include/basalt/kernels/q6k_vhead.hpp.
//
// Built with --use_fast_math like native_mmvq.cu, whose Q6_K x q8_1 dot this repeats on rescored rows.
#include "basalt/kernels/q6k_vhead.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace basalt::kernels {
namespace {

constexpr int QK = 256, Q8K = 32, WARP = 32;
constexpr int VT = 4;                // virtual threads per lane: native_mmvq's four warps of one row
constexpr int VHIST = 1024;          // bins per column of the disjoint-chunk maximum histogram
constexpr float VBIN = 8.0f;         // bins per logit unit, centred on zero
constexpr int VRESCORE = 512;        // threads of a rescoring block
constexpr int VLIST = 8 * VRESCORE;  // its list: two scan steps of 4 rows per thread
constexpr float VDELTA = 4.0f;       // rescored: within this of the column's 64th best (approximate) logit
constexpr int VKEEP = 64;            // the sampler's widest list
constexpr int VTARGET = 2048;        // target disjoint tile-group maxima in the histogram (independent of SM count)

struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q6KBlock) == 210 && sizeof(Q81Block) == 36);

struct VScratch {   // the scoring kernel's last block leaves its part zeroed for the next call
    unsigned hist[8][VHIST];
    float thr[8];
    unsigned done_score;
};

__host__ __device__ constexpr int v_xblk(int bpr) { return bpr * (QK / Q8K); }
__host__ __device__ constexpr int v_quads(int bpr) { return bpr * 2; }
__host__ __device__ constexpr int v_warps(int bpr) { return v_quads(bpr) / 5; }   // 5 quads (20 groups) per warp
__host__ __device__ inline size_t vtiles(int64_t n) { return (size_t) (n / 16); }
__host__ __device__ inline size_t vlevels_bytes(int bpr, int64_t n) { return vtiles(n) * (size_t) v_quads(bpr) * 32 * 16; }

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}

// the 16-bit loads of native_mmvq's load_int_b2: blocks are only two-byte aligned
__device__ __forceinline__ int load_b2(const void* ptr, int i32) {
    const uint16_t* x = static_cast<const uint16_t*>(ptr);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

// native_mmvq's Q6KTraits::load for lane `iqs`: the weight half of one virtual thread's dot
struct W6 {
    int vl, vh;
    int sc;      // the two signed scales, bytes 0 and 1
    float d;
};
__device__ __forceinline__ W6 q6_load(const Q6KBlock* __restrict__ b, int iqs) {
    W6 r;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    r.vl = load_b2(b->ql, iqs);
    r.vh = load_b2(b->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    r.sc = (int) (uint8_t) b->scales[scale_offset] | ((int) (uint8_t) b->scales[scale_offset + 4] << 8);
    r.d = __half2float(b->d);
    return r;
}

// a column in shared memory: per q8_1 block b and position p (0..7), {q[p], the block's scale as float}
__device__ __forceinline__ float q6_apply(const W6& r, const int2* __restrict__ x, int kby, int iqs) {
    const int bo = 4 * (iqs / 16) + (iqs % 16) / 8;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 e = x[(kby + bo + 2 * i) * 8 + iqs % 8];
        const int sc = (int) (int8_t) (r.sc >> (8 * i));
        const int vil = (r.vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((r.vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += __int_as_float(e.y) * (DP4A(vi, e.x, 0) * sc);
    }
    return r.d * sumf;
}

// One row's logit by one warp in native_mmvq's exact 4-warp order (warp v owns kbx = v, v + 4, ...).
template <int BPR>
__device__ __forceinline__ float q6k_row_one(const Q6KBlock* __restrict__ w, const int2* __restrict__ x, int lane) {
    float p[VT] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int v = 0; v < VT; ++v) {
#pragma unroll
        for (int kbx = v; kbx < BPR; kbx += VT)
            p[v] += q6_apply(q6_load(w + kbx, lane), x, kbx * (QK / Q8K), lane);
    }
    float t = p[0];
#pragma unroll
    for (int v = 1; v < VT; ++v) t += p[v];
    return warp_sum(t);
}

__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

// Copy layout, per tile of 16 rows and quad q of 32-weight groups (groups 4q..4q+3): one uint4 of levels per lane of
// an m16n8k32 A fragment (word k: group 4q+k), then per row pair (g, g + 8) a uint4 of four half2 scales.  Word k of
// lane (g, t) holds the levels of rows g and g + 8 at k-offsets 4t..4t+3 and 16+4t..16+4t+3: register r of the
// fragment is (word >> 2r) & 0x03030303.
template <int BPR>
__global__ void q6k_vproxy_pack_kernel(const Q6KBlock* __restrict__ q6, int64_t n, uint32_t* __restrict__ wq,
                                       __half* __restrict__ sc) {
    constexpr int XBLK = v_xblk(BPR);
    constexpr int VQ = v_quads(BPR);
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * XBLK) return;
    const int64_t row = i / XBLK;
    const int g = (int) (i % XBLK);
    const Q6KBlock* b = q6 + (size_t) row * BPR + g / 8;
    const float d = __half2float(b->d);
    float w[32];
    for (int l = 0; l < 32; ++l) {
        const int k = (g % 8) * 32 + l;
        const int h = k / 128, quarter = (k % 128) / 32, ll = k % 32;
        const int lo = (b->ql[64 * h + ll + 32 * (quarter & 1)] >> (4 * (quarter >> 1))) & 0xF;
        const int hi = (b->qh[32 * h + ll] >> (2 * quarter)) & 3;
        w[l] = d * (float) b->scales[8 * h + ll / 16 + 2 * quarter] * (float) ((lo | (hi << 4)) - 32);
    }
    float sh;
    const __half hs = px::fit_group<true>(w, sh);
    const size_t tile = (size_t) (row >> 4);
    const int rr = (int) (row & 15), gg = rr & 7, hi8 = rr >> 3, q = g / 4, k = g % 4;
    for (int t = 0; t < 4; ++t) {
        uint32_t word = 0u;
        for (int half = 0; half < 2; ++half)   // registers hi8 (k-offsets 4t..) and 2 + hi8 (16 + 4t..)
            for (int bb = 0; bb < 4; ++bb)
                word |= (uint32_t) px::level(w[16 * half + 4 * t + bb], sh) << (8 * bb + 2 * (2 * half + hi8));
        atomicOr(wq + ((tile * VQ + q) * 32 + gg * 4 + t) * 4 + k, word);
    }
    sc[(((tile * VQ + q) * 8 + gg) * 4 + k) * 2 + hi8] = hs;
}

// Flush one disjoint chunk of tiles' column maxima (16 lanes per column) into the histogram and reset vmax.
template <int NC>
__device__ __forceinline__ void emit_vscore_max(float& vmax, int lane, int ocol, VScratch* vs) {
#pragma unroll
    for (int o = 8; o; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
    if ((lane & 15) == 0 && ocol < NC && vmax > __int_as_float(0xff800000)) {
        const int bin = min(VHIST - 1, max(0, (int) floorf(vmax * VBIN) + VHIST / 2));
        atomicAdd(&vs->hist[ocol][bin], 1u);
    }
    vmax = __int_as_float(0xff800000);
}

// Approximate logits of every row into y, persistent blocks of WARPS warps (4 for BPR=10, 8 for BPR=20);
// warp w holds groups 20w..20w+19 of every tile (its column fragments stay in registers) and the block adds the
// partial sums in warp order.  Each block flushes disjoint tile-group maxima into the histogram so even GPUs with
// fewer than VKEEP active blocks collect >> VKEEP maxima.
template <int BPR, int NC>
__global__ void __launch_bounds__(v_warps(BPR) * WARP) q6k_vscore_kernel(const uint4* __restrict__ wq,
                                                                          const uint4* __restrict__ sc,
                                                                          const Q81Block* __restrict__ x,
                                                                          float* __restrict__ y, int n_out,
                                                                          VScratch* __restrict__ vs,
                                                                          const int* __restrict__ col_from) {
    constexpr int XBLK = v_xblk(BPR);
    constexpr int VQ = v_quads(BPR);
    constexpr int WARPS = v_warps(BPR);
    constexpr int THREADS = WARPS * WARP;
    static_assert(WARPS * 5 == VQ && WARPS >= 4, "five quads per warp, at least 128 threads for 8 output columns");
    __shared__ float4 xf[XBLK][4];   // per group and column pair: the two scales, then -1.5 x scale x sum of q
    __shared__ float red[WARPS][16][9];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_tiles = n_out / 16;
    int tile = blockIdx.x;
    uint4 cw[5], cs[5];
    if (tile < n_tiles) {
#pragma unroll
        for (int j = 0; j < 5; ++j) {   // constant data: read before the wait
            cw[j] = __ldcs(wq + ((size_t) tile * VQ + warp * 5 + j) * 32 + lane);
            cs[j] = __ldcs(sc + ((size_t) tile * VQ + warp * 5 + j) * 8 + g);
        }
    }
    pdl_wait();
    // no column's pick is used: every block leaves at once (no histogram entry, so the scratch stays clear)
    if (col_from != nullptr && *(volatile const int*) col_from >= NC) return;
    for (int i = tid; i < XBLK * 8; i += THREADS) {
        const int grp = i >> 3, col = i & 7;
        float dd = 0.0f, xs = 0.0f;
        if (col < NC) {
            const Q81Block* b = x + (size_t) col * XBLK + grp;
            const int* q = reinterpret_cast<const int*>(b->qs);
            int sum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
            dd = __low2float(b->ds);
            xs = -1.5f * dd * (float) sum;
        }
        float* f = reinterpret_cast<float*>(&xf[grp][col >> 1]);
        f[col & 1] = dd;
        f[2 + (col & 1)] = xs;
    }
    uint32_t bf[20][2];
#pragma unroll
    for (int j = 0; j < 20; ++j) {
        const int grp = warp * 20 + j;
        if (g < NC) {
            const int* q = reinterpret_cast<const int*>(x[(size_t) g * XBLK + grp].qs);
            bf[j][0] = (uint32_t) __ldg(q + t);
            bf[j][1] = (uint32_t) __ldg(q + 4 + t);
        } else {
            bf[j][0] = bf[j][1] = 0u;
        }
    }
    __syncthreads();
    const int orow = tid & 15, ocol = tid >> 4;
    const int chunk = max(1, n_tiles / VTARGET);
    int sub = 0;
    float vmax = __int_as_float(0xff800000);
    for (; tile < n_tiles; tile += gridDim.x) {
        const int nt = tile + gridDim.x;
        uint4 nw[5], ns[5];
        if (nt < n_tiles) {
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                nw[j] = __ldcs(wq + ((size_t) nt * VQ + warp * 5 + j) * 32 + lane);
                ns[j] = __ldcs(sc + ((size_t) nt * VQ + warp * 5 + j) * 8 + g);
            }
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const uint32_t ww[4] = {cw[j].x, cw[j].y, cw[j].z, cw[j].w};
            const uint32_t ss[4] = {cs[j].x, cs[j].y, cs[j].z, cs[j].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int jj = j * 4 + k;
                const uint32_t a[4] = {ww[k] & 0x03030303u, (ww[k] >> 2) & 0x03030303u, (ww[k] >> 4) & 0x03030303u,
                                       (ww[k] >> 6) & 0x03030303u};
                int c[4];
                mma_s8(c, a, bf[jj][0], bf[jj][1]);
                const float4 f = xf[warp * 20 + jj][t];
                const float2 s2 = __half22float2(*reinterpret_cast<const half2*>(&ss[k]));
                acc[0] += s2.x * fmaf(f.x, (float) c[0], f.z);
                acc[1] += s2.x * fmaf(f.y, (float) c[1], f.w);
                acc[2] += s2.y * fmaf(f.x, (float) c[2], f.z);
                acc[3] += s2.y * fmaf(f.y, (float) c[3], f.w);
            }
        }
        red[warp][g][2 * t] = acc[0];
        red[warp][g][2 * t + 1] = acc[1];
        red[warp][g + 8][2 * t] = acc[2];
        red[warp][g + 8][2 * t + 1] = acc[3];
        __syncthreads();
        if (ocol < NC) {
            float v = red[0][orow][ocol];
#pragma unroll
            for (int w = 1; w < WARPS; ++w) v += red[w][orow][ocol];
            y[(size_t) ocol * n_out + (size_t) tile * 16 + orow] = v;
            vmax = fmaxf(vmax, v);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 5; ++j) { cw[j] = nw[j]; cs[j] = ns[j]; }
        if (++sub == chunk) {
            emit_vscore_max<NC>(vmax, lane, ocol, vs);
            sub = 0;
        }
    }
    if (sub > 0) emit_vscore_max<NC>(vmax, lane, ocol, vs);
    // the last block: each column's threshold, the lower edge of the bin holding the 64th largest chunk maximum
    // (so at or below the 64th largest logit) less VDELTA; then the histogram is cleared
    __shared__ bool last;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done_score, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int c = warp; c < NC; c += WARPS) {
        unsigned v[VHIST / 32], tot[VHIST / 32];   // lane l of row i: bin 32 i + l
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int row = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (row < 0) {
                if (run + tot[i] >= (unsigned) VKEEP) { row = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (row >= 0) {
            unsigned suf = row_v;   // this bin's count and those of the bins above it in the row
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= (unsigned) VKEEP);
            bin = row * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)   // fewer than VKEEP maxima, or the lowest bin: every row
            vs->thr[c] = bin > 0 ? (float) (bin - VHIST / 2) / VBIN - VDELTA : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done_score = 0u;
}

// The rows at or above their column's threshold, rescored exactly (native_mmvq's bits).  Each block scans its slots of
// 4 rows and lists its rows in shared memory; whenever another scan step could overflow the list, and at the end, the
// block's warps rescore the list, a warp per (row, column).  Every listed row is rescored whatever the count, so a
// column's rows are the same bits at every window width.
template <int BPR>
__global__ void __launch_bounds__(VRESCORE) q6k_vrescore_kernel(const Q6KBlock* __restrict__ w,
                                                                const Q81Block* __restrict__ x, float* __restrict__ y,
                                                                int n_out, int ncols, const VScratch* __restrict__ vs,
                                                                const int* __restrict__ col_from) {
    constexpr int XBLK = v_xblk(BPR);
    extern __shared__ __align__(16) int2 xv[];   // the columns' q8_1 values, then the block's list
    uint32_t* list = reinterpret_cast<uint32_t*>(xv + (size_t) ncols * XBLK * 8);
    __shared__ float thr[8];
    __shared__ unsigned count;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    pdl_wait();
    // the columns below `cf` keep their approximate logits: their picks are discarded
    const int cf = col_from != nullptr ? max(0, *(volatile const int*) col_from) : 0;
    if (cf >= ncols) return;
    for (int i = tid; i < ncols * XBLK * 8; i += blockDim.x) {
        const int b = i / 8, pos = i % 8;
        const Q81Block* blk = x + b;
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xv[i] = make_int2(__ldg(reinterpret_cast<const int*>(blk->qs) + pos),
                          __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))));
    }
    if (tid < ncols) thr[tid] = __ldcg(&vs->thr[tid]);
    if (tid == 0) count = 0u;
    __syncthreads();
    const int n4 = n_out / 4;
    const int total = ncols * n4;
    constexpr int step = VRESCORE;
    for (int i0 = cf * n4 + blockIdx.x * step; i0 < total; i0 += gridDim.x * step) {
        const int i = i0 + tid;
        unsigned m = 0u;
        int col = 0, r4 = 0;
        if (i < total) {
            col = i / n4;
            r4 = i - col * n4;
            const float4 v = __ldcg(reinterpret_cast<const float4*>(y + (size_t) col * n_out) + r4);
            const float th = thr[col];
            m = (v.x >= th ? 1u : 0u) | (v.y >= th ? 2u : 0u) | (v.z >= th ? 4u : 0u) | (v.w >= th ? 8u : 0u);
        }
        const int cnt = __popc(m);
        int pre = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, pre, o);
            if (lane >= o) pre += u;
        }
        const int wtot = __shfl_sync(0xffffffffu, pre, 31);
        bool full = false;   // the list cannot take another step
        if (wtot > 0) {
            unsigned base = 0;
            if (lane == 31) base = atomicAdd(&count, (unsigned) wtot);
            base = __shfl_sync(0xffffffffu, base, 31);
            full = base + (unsigned) wtot > (unsigned) (VLIST - 4 * step);
            base += (unsigned) (pre - cnt);
            for (int b = 0; b < 4; ++b)
                if (m & (1u << b)) list[base++] = ((uint32_t) col << 18) | (uint32_t) (4 * r4 + b);
        }
        // one decision per block, taken after every write of the step; the count is read only inside, where
        // nothing writes it before the reset's barrier
        if (__syncthreads_or(full) || i0 + gridDim.x * step >= total) {
            const unsigned n = count;
            for (unsigned c = (unsigned) warp; c < n; c += VRESCORE / 32) {
                const uint32_t e = list[c];
                const int row = (int) (e & 0x3ffffu), cc = (int) (e >> 18);
                const float v = q6k_row_one<BPR>(w + (size_t) row * BPR, xv + (size_t) cc * XBLK * 8, lane);
                if (lane == 0) y[(size_t) cc * n_out + row] = v;
            }
            __syncthreads();
            if (tid == 0) count = 0u;
            __syncthreads();
        }
    }
}

template <int BPR>
constexpr size_t vrescore_smem(int ncols) {
    return (size_t) ncols * (size_t) v_xblk(BPR) * 8 * sizeof(int2) + VLIST * sizeof(uint32_t);
}
static_assert(vrescore_smem<20>(8) <= 99u * 1024u, "max rescore dynamic smem must fit within sm_120's 99 KiB opt-in limit");

int cur_device() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        basalt::log::error("basalt", "q6k_vhead: device %d out of range", dev);
        std::abort();
    }
    return dev;
}

std::mutex& vhead_mutex() {
    static std::mutex m;
    return m;
}

// One grid size for every column count: the blocks' rows, so their maxima and the thresholds, and with them which rows
// are exact, do not depend on the window's width.
template <int BPR>
int vscore_grid(int n_out) {
    static std::atomic<int> grid_max[64];
    const int dev = cur_device();
    int gm = grid_max[dev].load(std::memory_order_acquire);
    if (gm == 0) {
        int sms = 0, per_sm = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, q6k_vscore_kernel<BPR, 8>, v_warps(BPR) * WARP, 0);
        gm = (sms > 0 ? sms : 1) * (per_sm > 0 ? per_sm : 1);
        grid_max[dev].store(gm, std::memory_order_release);
    }
    const int tiles = n_out / 16;
    return tiles < gm ? tiles : gm;
}

template <int BPR, int NC>
void vscore_launch(const void* proxy, const void* x, float* y, int n_out, VScratch* vs, const int* col_from,
                   cudaStream_t s) {
    const unsigned grid = (unsigned) vscore_grid<BPR>(n_out);
    const uint4* wq = (const uint4*) proxy;
    const uint4* sc = (const uint4*) ((const char*) proxy + vlevels_bytes(BPR, n_out));
    launch_pdl(q6k_vscore_kernel<BPR, NC>, dim3(grid), dim3(v_warps(BPR) * WARP), 0, s, wq, sc, (const Q81Block*) x, y,
               n_out, vs, col_from);
}

template <int BPR>
void vhead_dispatch(const void* proxy, const void* weights, const void* x_q8_1, float* y, int n_out, int ncols,
                    VScratch* vs, const int* col_from, cudaStream_t s) {
    switch (ncols) {
        case 1: vscore_launch<BPR, 1>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 2: vscore_launch<BPR, 2>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 3: vscore_launch<BPR, 3>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 4: vscore_launch<BPR, 4>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 5: vscore_launch<BPR, 5>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 6: vscore_launch<BPR, 6>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        case 7: vscore_launch<BPR, 7>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
        default: vscore_launch<BPR, 8>(proxy, x_q8_1, y, n_out, vs, col_from, s); break;
    }
    static int sms[64] = {};
    static std::atomic<bool> ready[64];
    const int dev = cur_device();
    if (!ready[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(vhead_mutex());
        if (!ready[dev].load(std::memory_order_relaxed)) {
            cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
            const cudaError_t ae = cudaFuncSetAttribute(
                q6k_vrescore_kernel<BPR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) vrescore_smem<BPR>(8));
            if (ae != cudaSuccess) {
                basalt::log::error("basalt", "q6k_vhead: shared-memory opt-in failed: %s", cudaGetErrorString(ae));
                std::abort();
            }
            if (sms[dev] <= 0) sms[dev] = 1;
            ready[dev].store(true, std::memory_order_release);
        }
    }
    launch_pdl(q6k_vrescore_kernel<BPR>, dim3((unsigned) sms[dev]), dim3(VRESCORE), vrescore_smem<BPR>(ncols), s,
               (const Q6KBlock*) weights, (const Q81Block*) x_q8_1, y, n_out, ncols, (const VScratch*) vs, col_from);
}

template <int BPR>
void vproxy_pack_dispatch(const void* q6k_rows, int64_t n, void* proxy, cudaStream_t s) {
    cudaMemsetAsync(proxy, 0, vlevels_bytes(BPR, n), s);
    const int64_t total = n * v_xblk(BPR);
    q6k_vproxy_pack_kernel<BPR><<<(unsigned) ((total + 127) / 128), 128, 0, s>>>(
        (const Q6KBlock*) q6k_rows, n, (uint32_t*) proxy, (__half*) ((char*) proxy + vlevels_bytes(BPR, n)));
}

constexpr int vhead_bpr(int n_in) {
    if (n_in <= 0 || (n_in % QK) != 0) return 0;
    const int bpr = n_in / QK;
    return (bpr == 10 || bpr == 20) ? bpr : 0;
}

}  // namespace

size_t q6k_vproxy_bytes(int n_in, int64_t n) {
    const int bpr = vhead_bpr(n_in);
    if (!bpr || n <= 0 || n % 16 != 0) return 0;
    return vlevels_bytes(bpr, n) + vtiles(n) * (size_t) v_quads(bpr) * 8 * 16;
}

void q6k_vproxy_pack(const void* q6k_rows, int n_in, int64_t n, void* proxy, void* stream) {
    const int bpr = vhead_bpr(n_in);
    if (!bpr || n <= 0 || n % 16 != 0) {
        basalt::log::error("basalt", "q6k_vproxy_pack: unsupported shape (n_in %d, rows %lld)", n_in, (long long) n);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    if (bpr == 10) vproxy_pack_dispatch<10>(q6k_rows, n, proxy, s);
    else vproxy_pack_dispatch<20>(q6k_rows, n, proxy, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_vproxy_pack: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

size_t q6k_vhead_scratch_bytes() { return sizeof(VScratch); }

bool q6k_vhead_supported(int n_in, int n_out, int ncols) {
    return vhead_bpr(n_in) != 0 && n_out > 0 && n_out % 16 == 0 && n_out <= (1 << 18) && ncols >= 1 &&
           ncols <= 8;
}

void q6k_vhead(const void* proxy, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
               void* scratch, void* stream, const int* col_from) {
    const int bpr = vhead_bpr(n_in);
    if (!q6k_vhead_supported(n_in, n_out, ncols) || !proxy || !weights || !x_q8_1 || !y || !scratch) {
        basalt::log::error("basalt", "q6k_vhead: unsupported shape (n_in %d, n_out %d, ncols %d)", n_in, n_out, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    VScratch* vs = (VScratch*) scratch;
    if (bpr == 10) vhead_dispatch<10>(proxy, weights, x_q8_1, y, n_out, ncols, vs, col_from, s);
    else vhead_dispatch<20>(proxy, weights, x_q8_1, y, n_out, ncols, vs, col_from, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "q6k_vhead: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
