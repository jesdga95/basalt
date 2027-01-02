// src/kernels/cuda/mx_vhead.cu - see include/basalt/kernels/mx_vhead.hpp.
//
// Two-stage MXFP8 verify head: 2-bit int8 tensor-core proxy scoring (same tile layout and disjoint-chunk histogram as
// q6k_vhead.cu) followed by exact MXFP8 FP16 tensor-core rescoring matching native_mxfp8_mmvq bit-for-bit.
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "mx_mma.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace basalt::kernels {
namespace {

constexpr int kMxBlock = 132;        // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes
constexpr int WARP = 32;
constexpr int VHIST = 1024;          // bins per column of the disjoint-chunk maximum histogram
constexpr float VBIN = 8.0f;         // bins per logit unit, centred on zero
constexpr int VRESCORE = 512;        // threads of a rescoring block (16 warps)
constexpr int VLIST = 8 * VRESCORE;  // candidate list per block (4096 rows: two 2048-row steps max)
constexpr float VDELTA = 4.0f;       // rescored: within this of the column's 64th best (approximate) logit
constexpr float VDEPTH_DELTA = 12.0f; // ... and within this and the caller's `depth` of the best one
constexpr int VKEEP = 64;            // the sampler's widest narrow list
constexpr int VTARGET = 2048;        // target disjoint tile-group maxima in the histogram (independent of SM count)

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

struct VScratch {   // the scoring kernel's last block leaves its part zeroed for the next call
    unsigned hist[kMxVheadMaxCols][VHIST];
    float thr[kMxVheadMaxCols];
    unsigned done_score;
};

__host__ __device__ constexpr int v_xblk(int n_in) { return n_in / 32; }
__host__ __device__ constexpr int v_quads(int n_in) { return n_in / 128; }
__host__ __device__ constexpr int v_warps(int n_in) { return n_in == 2048 ? 4 : 8; }
__host__ __device__ constexpr int v_qpw(int n_in) { return v_quads(n_in) / v_warps(n_in); }
__host__ __device__ constexpr int v_gpw(int n_in) { return v_qpw(n_in) * 4; }
__host__ __device__ inline size_t vtiles(int64_t n) { return (size_t) (n / 16); }
__host__ __device__ inline size_t vlevels_bytes(int n_in, int64_t n) {
    return vtiles(n) * (size_t) v_quads(n_in) * 32 * 16;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
#endif

// Cooperative 16-warp (WPB=16) exact 16-row x up-to-8-column MXFP8 product, matching native_mxfp8_mmvq's 8-logical-warp
// 4-chain reduction tree bit-for-bit.  Only entries whose 8-bit column mask enables `col` are written back to `y`
// (column c at y + c ld_y).
template <int N_IN>
__device__ __forceinline__ void mx_rescore_group16(const uint8_t* __restrict__ w_base,
                                                   const uint32_t* __restrict__ x_u32, float* __restrict__ y,
                                                   int64_t ld_y, int c0, int sc, const uint32_t* __restrict__ list,
                                                   unsigned grp, unsigned n, int tid, float* __restrict__ s_part) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NB = N_IN / 32;
    constexpr int XWORDS = NB * 9;
    constexpr int64_t RB = (int64_t) (N_IN / 128) * kMxBlock;
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wp_lo = wp & 7, wp_hi = wp >> 3;
    const unsigned base = grp * 16u;
    const unsigned ia = base + (unsigned) g;
    const unsigned ib = ia + 8u;
    const int row_a = (int) (list[ia < n ? ia : n - 1u] & 0x00ffffffu);
    const int row_b = (int) (list[ib < n ? ib : n - 1u] & 0x00ffffffu);
    const uint8_t* wra = w_base + (int64_t) row_a * RB;
    const uint8_t* wrb = w_base + (int64_t) row_b * RB;
    const uint32_t* xg = g < sc ? x_u32 + (int64_t) (c0 + g) * XWORDS : nullptr;
    const uint32_t* x0 = 2 * t < sc ? x_u32 + (int64_t) (c0 + 2 * t) * XWORDS : nullptr;
    const uint32_t* x1 = 2 * t + 1 < sc ? x_u32 + (int64_t) (c0 + 2 * t + 1) * XWORDS : nullptr;
    float acc[2][4] = {};
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (int m = 0; m < (NB + 15) / 16; ++m) {
        const int u = wp + 16 * m;
        if (u >= NB) break;
        const int s = m & 1;
        const uint8_t* ba = wra + (u >> 2) * kMxBlock;
        const uint8_t* qa = ba + 4 + 32 * (u & 3) + 4 * t;
        const uint32_t wa0 = __ldg(reinterpret_cast<const uint32_t*>(qa));
        const uint32_t wa1 = __ldg(reinterpret_cast<const uint32_t*>(qa + 16));
        const uint8_t* bb = wrb + (u >> 2) * kMxBlock;
        const uint8_t* qb = bb + 4 + 32 * (u & 3) + 4 * t;
        const uint32_t wb0 = __ldg(reinterpret_cast<const uint32_t*>(qb));
        const uint32_t wb1 = __ldg(reinterpret_cast<const uint32_t*>(qb + 16));
        const uint32_t a0[4] = {mxmma::e4m3x2_half2(wa0), mxmma::e4m3x2_half2(wb0), mxmma::e4m3x2_half2(wa0 >> 16),
                                mxmma::e4m3x2_half2(wb0 >> 16)};
        const uint32_t a1[4] = {mxmma::e4m3x2_half2(wa1), mxmma::e4m3x2_half2(wb1), mxmma::e4m3x2_half2(wa1 >> 16),
                                mxmma::e4m3x2_half2(wb1 >> 16)};
        const float dwa = mxmma::ue8m0_f32(__ldg(ba + (u & 3)));
        const float dwb = mxmma::ue8m0_f32(__ldg(bb + (u & 3)));
        const uint32_t q0 = xg ? __ldg(xg + 9 * u + 1 + t) : 0u;
        const uint32_t q1 = xg ? __ldg(xg + 9 * u + 5 + t) : 0u;
        const float d0 =
            x0 ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0 + 9 * u)))) : 0.0f;
        const float d1 =
            x1 ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1 + 9 * u)))) : 0.0f;
        uint32_t b00, b01, b10, b11;
        mxmma::s8x4_half2(q0, b00, b01);
        mxmma::s8x4_half2(q1, b10, b11);
        float c[4];
        mxmma::mma_f16_k16(c, a0, b00, b01, kZero);
        mxmma::mma_f16_k16(c, a1, b10, b11, c);
        acc[s][0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc[s][0]);
        acc[s][1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc[s][1]);
        acc[s][2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc[s][2]);
        acc[s][3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc[s][3]);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int col = 2 * t + (q & 1), row = 8 * (q >> 1) + g;
        s_part[(col * 16 + row) * 17 + wp_hi * 8 + wp_lo] = __fadd_rn(acc[0][q], acc[1][q]);
    }
    __syncthreads();
    if (tid < 128) {
        const int row = tid & 15, col = tid >> 4;
        const unsigned idx = base + (unsigned) row;
        if (col < sc && idx < n) {
            const uint32_t entry = list[idx];
            if ((entry >> 24) & (1u << col)) {
                const float* p = s_part + (col * 16 + row) * 17;
                float wv[8];
#pragma unroll
                for (int w = 0; w < 8; ++w) wv[w] = __fadd_rn(p[w], p[8 + w]);
                const float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
                const float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
                y[(size_t) (c0 + col) * (size_t) ld_y + (size_t) (entry & 0x00ffffffu)] = __fadd_rn(r0, r1);
            }
        }
    }
    __syncthreads();
#else
    (void) w_base; (void) x_u32; (void) y; (void) ld_y; (void) c0; (void) sc; (void) list; (void) grp; (void) n;
    (void) tid; (void) s_part;
    __trap();
#endif
}

// One thread per 32-weight group: fit MXFP8 weights into the 2-bit int8 tensor-core proxy layout.
template <int N_IN>
__global__ void mx_vproxy_pack_kernel(const uint8_t* __restrict__ head, int64_t n, uint32_t* __restrict__ wq,
                                      __half* __restrict__ sc) {
    constexpr int XBLK = v_xblk(N_IN);
    constexpr int VQ = v_quads(N_IN);
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * XBLK) return;
    const int64_t row = i / XBLK;
    const int g = (int) (i % XBLK);
    const uint8_t* blk = head + (size_t) row * (N_IN / 128) * kMxBlock + (size_t) (g / 4) * kMxBlock;
    const float d = mxmma::ue8m0_f32(blk[g % 4]);
    const uint8_t* q = blk + 4 + 32 * (g % 4);
    float w[32];
    for (int l = 0; l < 32; l += 2) {
        const uint32_t h2 = mxmma::e4m3x2_half2((uint32_t) q[l] | ((uint32_t) q[l + 1] << 8));
        const __half2 v = *reinterpret_cast<const __half2*>(&h2);
        w[l] = d * __low2float(v);
        w[l + 1] = d * __high2float(v);
    }
    float sh;
    const __half hs = px::fit_group<true>(w, sh);
    const size_t tile = (size_t) (row >> 4);
    const int rr = (int) (row & 15), gg = rr & 7, hi8 = rr >> 3, quad = g / 4, k = g % 4;
    for (int t = 0; t < 4; ++t) {
        uint32_t word = 0u;
        for (int half = 0; half < 2; ++half)
            for (int bb = 0; bb < 4; ++bb)
                word |= (uint32_t) px::level(w[16 * half + 4 * t + bb], sh) << (8 * bb + 2 * (2 * half + hi8));
        atomicOr(wq + ((tile * VQ + quad) * 32 + gg * 4 + t) * 4 + k, word);
    }
    sc[(((tile * VQ + quad) * 8 + gg) * 4 + k) * 2 + hi8] = hs;
}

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

// Approximate logits of every row into y for 1..8 columns, persistent blocks of WARPS warps.
template <int N_IN, int NC>
__global__ void __launch_bounds__(v_warps(N_IN) * WARP) mx_vscore_kernel(const uint4* __restrict__ wq,
                                                                          const uint4* __restrict__ sc,
                                                                          const Q81Block* __restrict__ x,
                                                                          float* __restrict__ y, int n_out,
                                                                          VScratch* __restrict__ vs,
                                                                          const int* __restrict__ col_from,
                                                                          int64_t ld_y, float depth) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int XBLK = v_xblk(N_IN);
    constexpr int VQ = v_quads(N_IN);
    constexpr int WARPS = v_warps(N_IN);
    constexpr int QPW = v_qpw(N_IN);
    constexpr int GPW = v_gpw(N_IN);
    constexpr int THREADS = WARPS * WARP;
    static_assert(WARPS * QPW == VQ && WARPS >= 4, "exact quad split and >= 128 threads for 8 output columns");
    __shared__ float4 xf[XBLK][4];
    __shared__ float red[WARPS][16][9];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_tiles = n_out / 16;
    int tile = blockIdx.x;
    uint4 cw[QPW], cs[QPW];
    if (tile < n_tiles) {
#pragma unroll
        for (int j = 0; j < QPW; ++j) {
            cw[j] = __ldcs(wq + ((size_t) tile * VQ + warp * QPW + j) * 32 + lane);
            cs[j] = __ldcs(sc + ((size_t) tile * VQ + warp * QPW + j) * 8 + g);
        }
    }
    pdl_wait();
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
    uint32_t bf[GPW][2];
#pragma unroll
    for (int j = 0; j < GPW; ++j) {
        const int grp = warp * GPW + j;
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
        uint4 nw[QPW], ns[QPW];
        if (nt < n_tiles) {
#pragma unroll
            for (int j = 0; j < QPW; ++j) {
                nw[j] = __ldcs(wq + ((size_t) nt * VQ + warp * QPW + j) * 32 + lane);
                ns[j] = __ldcs(sc + ((size_t) nt * VQ + warp * QPW + j) * 8 + g);
            }
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < QPW; ++j) {
            const uint32_t ww[4] = {cw[j].x, cw[j].y, cw[j].z, cw[j].w};
            const uint32_t ss[4] = {cs[j].x, cs[j].y, cs[j].z, cs[j].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int jj = j * 4 + k;
                const uint32_t a[4] = {ww[k] & 0x03030303u, (ww[k] >> 2) & 0x03030303u, (ww[k] >> 4) & 0x03030303u,
                                       (ww[k] >> 6) & 0x03030303u};
                int c[4];
                mma_s8(c, a, bf[jj][0], bf[jj][1]);
                const float4 f = xf[warp * GPW + jj][t];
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
            y[(size_t) ocol * (size_t) ld_y + (size_t) tile * 16 + orow] = v;
            vmax = fmaxf(vmax, v);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < QPW; ++j) { cw[j] = nw[j]; cs[j] = ns[j]; }
        if (++sub == chunk) {
            emit_vscore_max<NC>(vmax, lane, ocol, vs);
            sub = 0;
        }
    }
    if (sub > 0) emit_vscore_max<NC>(vmax, lane, ocol, vs);
    __shared__ bool last;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicInc(&vs->done_score, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int c = warp; c < NC; c += WARPS) {
        unsigned v[VHIST / 32], tot[VHIST / 32];
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0, top_v = 0;
        int row = -1, top = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (row < 0) {
                if (top < 0 && tot[i] > 0) { top = i; top_v = v[i]; }
                if (run + tot[i] >= (unsigned) VKEEP) { row = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (row >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= (unsigned) VKEEP);
            bin = row * 32 + 31 - __clz((int) m);
        }
        if (depth > 0.0f && bin > 0) {   // every row within `depth` of the best one too
            const int best = top * 32 + 31 - __clz((int) __ballot_sync(0xffffffffu, top_v > 0u));
            bin = min(bin, max(0, best - (int) ((depth + VDEPTH_DELTA - VDELTA) * VBIN)));
        }
        if (lane == 0)
            vs->thr[c] = bin > 0 ? (float) (bin - VHIST / 2) / VBIN - VDELTA : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
#else
    (void) wq; (void) sc; (void) x; (void) y; (void) n_out; (void) vs; (void) col_from; (void) ld_y;
    __trap();
#endif
}

__device__ __forceinline__ void emit_vscore_wide_max(float (&vmax_s)[kMxVheadMaxCols][16], int nslabs, int ncols,
                                                     int lane, int orow, int ocol, VScratch* vs) {
    for (int sl = 0; sl < nslabs; ++sl) {
        const int col = sl * 8 + ocol;
        float vm = (ocol < 8 && col < ncols) ? vmax_s[col][orow] : __int_as_float(0xff800000);
#pragma unroll
        for (int o = 8; o; o >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, o));
        if ((lane & 15) == 0 && ocol < 8 && col < ncols && vm > __int_as_float(0xff800000)) {
            const int bin = min(VHIST - 1, max(0, (int) floorf(vm * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[col][bin], 1u);
        }
        if (ocol < 8 && col < ncols) vmax_s[col][orow] = __int_as_float(0xff800000);
    }
}

// Approximate logits for 9..kMxVheadMaxCols columns: reads the 2-bit proxy tiles once per block and sweeps 8-column
// slabs over L2-resident x_q8_1, keeping every column bitwise identical to mx_vscore_kernel<N_IN, 1>.
template <int N_IN>
__global__ void __launch_bounds__(v_warps(N_IN) * WARP) mx_vscore_wide_kernel(const uint4* __restrict__ wq,
                                                                              const uint4* __restrict__ sc,
                                                                              const Q81Block* __restrict__ x,
                                                                              float* __restrict__ y, int n_out,
                                                                              int ncols, VScratch* __restrict__ vs,
                                                                              const int* __restrict__ col_from,
                                                                              int64_t ld_y, float depth) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int XBLK = v_xblk(N_IN);
    constexpr int VQ = v_quads(N_IN);
    constexpr int WARPS = v_warps(N_IN);
    constexpr int QPW = v_qpw(N_IN);
    constexpr int GPW = v_gpw(N_IN);
    constexpr int THREADS = WARPS * WARP;
    extern __shared__ __align__(16) uint2 xf_dyn[];
    __shared__ float red[WARPS][16][9];
    __shared__ float vmax_s[kMxVheadMaxCols][16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_tiles = n_out / 16;
    int tile = blockIdx.x;
    uint4 cw[QPW], cs[QPW];
    if (tile < n_tiles) {
#pragma unroll
        for (int j = 0; j < QPW; ++j) {
            cw[j] = __ldcs(wq + ((size_t) tile * VQ + warp * QPW + j) * 32 + lane);
            cs[j] = __ldcs(sc + ((size_t) tile * VQ + warp * QPW + j) * 8 + g);
        }
    }
    pdl_wait();
    if (col_from != nullptr && *(volatile const int*) col_from >= ncols) return;
    const int nslabs = (ncols + 7) >> 3;
    const int orow = tid & 15, ocol = tid >> 4;
    for (int sl = 0; sl < nslabs; ++sl) {
        for (int i = tid; i < XBLK * 8; i += THREADS) {
            const int grp = i >> 3, lc = i & 7, col = sl * 8 + lc;
            uint32_t pk = 0u;
            if (col < ncols) {
                const Q81Block* b = x + (size_t) col * XBLK + grp;
                const int* q = reinterpret_cast<const int*>(b->qs);
                int sum = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
                const uint16_t dd_bits = __half_as_ushort(__low2half(b->ds));
                const uint16_t sum_bits = (uint16_t) (int16_t) sum;
                pk = (uint32_t) dd_bits | ((uint32_t) sum_bits << 16);
            }
            reinterpret_cast<uint32_t*>(&xf_dyn[((size_t) sl * XBLK + grp) * 4 + (lc >> 1)])[lc & 1] = pk;
        }
        const int col = sl * 8 + ocol;
        if (ocol < 8 && col < ncols) vmax_s[col][orow] = __int_as_float(0xff800000);
    }
    __syncthreads();
    const int chunk = max(1, n_tiles / VTARGET);
    int sub = 0;
    for (; tile < n_tiles; tile += gridDim.x) {
        const int nt = tile + gridDim.x;
        uint4 nw[QPW], ns[QPW];
        if (nt < n_tiles) {
#pragma unroll
            for (int j = 0; j < QPW; ++j) {
                nw[j] = __ldcs(wq + ((size_t) nt * VQ + warp * QPW + j) * 32 + lane);
                ns[j] = __ldcs(sc + ((size_t) nt * VQ + warp * QPW + j) * 8 + g);
            }
        }
        for (int sl = 0; sl < nslabs; ++sl) {
            const int c0 = sl * 8;
            const int col_g = c0 + g;
            const bool valid_g = col_g < ncols;
            const Q81Block* xg = valid_g ? (x + (size_t) col_g * XBLK + warp * GPW) : nullptr;
            const uint2* xf_sl = xf_dyn + ((size_t) sl * XBLK + warp * GPW) * 4;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < QPW; ++j) {
                const uint32_t ww[4] = {cw[j].x, cw[j].y, cw[j].z, cw[j].w};
                const uint32_t ss[4] = {cs[j].x, cs[j].y, cs[j].z, cs[j].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int jj = j * 4 + k;
                    const uint32_t a[4] = {ww[k] & 0x03030303u, (ww[k] >> 2) & 0x03030303u,
                                           (ww[k] >> 4) & 0x03030303u, (ww[k] >> 6) & 0x03030303u};
                    uint32_t b0 = 0u, b1 = 0u;
                    if (valid_g) {
                        const int* q = reinterpret_cast<const int*>(xg[jj].qs);
                        b0 = (uint32_t) __ldg(q + t);
                        b1 = (uint32_t) __ldg(q + 4 + t);
                    }
                    int c[4];
                    mma_s8(c, a, b0, b1);
                    const uint2 pk = xf_sl[jj * 4 + t];
                    const float fx = __half2float(__ushort_as_half((uint16_t) (pk.x & 0xffffu)));
                    const float fy = __half2float(__ushort_as_half((uint16_t) (pk.y & 0xffffu)));
                    const float fz = -1.5f * fx * (float) (int16_t) (pk.x >> 16);
                    const float fw = -1.5f * fy * (float) (int16_t) (pk.y >> 16);
                    const float2 s2 = __half22float2(*reinterpret_cast<const half2*>(&ss[k]));
                    acc[0] += s2.x * fmaf(fx, (float) c[0], fz);
                    acc[1] += s2.x * fmaf(fy, (float) c[1], fw);
                    acc[2] += s2.y * fmaf(fx, (float) c[2], fz);
                    acc[3] += s2.y * fmaf(fy, (float) c[3], fw);
                }
            }
            red[warp][g][2 * t] = acc[0];
            red[warp][g][2 * t + 1] = acc[1];
            red[warp][g + 8][2 * t] = acc[2];
            red[warp][g + 8][2 * t + 1] = acc[3];
            __syncthreads();
            if (ocol < 8 && c0 + ocol < ncols) {
                float v = red[0][orow][ocol];
#pragma unroll
                for (int w = 1; w < WARPS; ++w) v += red[w][orow][ocol];
                y[(size_t) (c0 + ocol) * (size_t) ld_y + (size_t) tile * 16 + orow] = v;
                vmax_s[c0 + ocol][orow] = fmaxf(vmax_s[c0 + ocol][orow], v);
            }
            __syncthreads();
        }
#pragma unroll
        for (int j = 0; j < QPW; ++j) { cw[j] = nw[j]; cs[j] = ns[j]; }
        if (++sub == chunk) {
            emit_vscore_wide_max(vmax_s, nslabs, ncols, lane, orow, ocol, vs);
            sub = 0;
        }
    }
    if (sub > 0) emit_vscore_wide_max(vmax_s, nslabs, ncols, lane, orow, ocol, vs);
    __shared__ bool last;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicInc(&vs->done_score, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int c = warp; c < ncols; c += WARPS) {
        unsigned v[VHIST / 32], tot[VHIST / 32];
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0, top_v = 0;
        int row = -1, top = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (row < 0) {
                if (top < 0 && tot[i] > 0) { top = i; top_v = v[i]; }
                if (run + tot[i] >= (unsigned) VKEEP) { row = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (row >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= (unsigned) VKEEP);
            bin = row * 32 + 31 - __clz((int) m);
        }
        if (depth > 0.0f && bin > 0) {   // every row within `depth` of the best one too
            const int best = top * 32 + 31 - __clz((int) __ballot_sync(0xffffffffu, top_v > 0u));
            bin = min(bin, max(0, best - (int) ((depth + VDEPTH_DELTA - VDELTA) * VBIN)));
        }
        if (lane == 0)
            vs->thr[c] = bin > 0 ? (float) (bin - VHIST / 2) / VBIN - VDELTA : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
#else
    (void) wq; (void) sc; (void) x; (void) y; (void) n_out; (void) ncols; (void) vs; (void) col_from; (void) ld_y;
    __trap();
#endif
}

// Rescore every row at or above its column's threshold exactly (native_mxfp8_mmvq's bits), in 8-column slabs with
// 16 warps cooperating per 16-row group on FP16 tensor cores.  Each listed row carries an 8-bit column mask in its top
// byte so unioned candidates share weight loads while untouched columns keep their exact single-column approximate bits.
template <int N_IN, bool Striped = false>
__global__ void __launch_bounds__(VRESCORE) mx_vrescore_kernel(const uint8_t* __restrict__ w,
                                                               const uint32_t* __restrict__ x_u32,
                                                               float* __restrict__ y, int n_out, int ncols,
                                                               const VScratch* __restrict__ vs,
                                                               const int* __restrict__ col_from, int64_t ld_y) {
    __shared__ uint32_t list[Striped ? 4 * VRESCORE : VLIST];
    __shared__ float s_part[8 * 16 * 17];
    __shared__ float thr[8];
    __shared__ unsigned count;
    const int tid = threadIdx.x, lane = tid & 31;
    pdl_wait();
    const int cf = col_from != nullptr ? max(0, *(volatile const int*) col_from) : 0;
    if (cf >= ncols) return;
    const int n4 = n_out / 4;
    constexpr int step = VRESCORE;
    for (int c0 = (cf / 8) * 8; c0 < ncols; c0 += 8) {
        const int sc = min(8, ncols - c0);
        const int sc_from = max(0, cf - c0);
        if (tid < sc) thr[tid] = __ldcg(&vs->thr[c0 + tid]);
        if (tid == 0) count = 0u;
        __syncthreads();
        // Short windows fit a single scan across the grid. Interleave runs of four float4s
        // so a dense neighborhood of candidates cannot serialize one block's dot products.
        const int start = Striped ? 0 : (int) blockIdx.x * step;
        for (int i0 = start; i0 < n4; i0 += gridDim.x * step) {
            const int r4 = Striped ? ((tid / 4) * (int) gridDim.x + (int) blockIdx.x) * 4 + tid % 4 : i0 + tid;
            uint32_t cm0 = 0u, cm1 = 0u, cm2 = 0u, cm3 = 0u;
            if (r4 < n4) {
                for (int col = sc_from; col < sc; ++col) {
                    const float th = thr[col];
                    const float4 v =
                        __ldcg(reinterpret_cast<const float4*>(y + (size_t) (c0 + col) * (size_t) ld_y) + r4);
                    const uint32_t bit = 1u << col;
                    if (v.x >= th) cm0 |= bit;
                    if (v.y >= th) cm1 |= bit;
                    if (v.z >= th) cm2 |= bit;
                    if (v.w >= th) cm3 |= bit;
                }
            }
            const int cnt = (cm0 != 0u) + (cm1 != 0u) + (cm2 != 0u) + (cm3 != 0u);
            int pre = cnt;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int u = __shfl_up_sync(0xffffffffu, pre, o);
                if (lane >= o) pre += u;
            }
            const int wtot = __shfl_sync(0xffffffffu, pre, 31);
            bool full = false;
            if (wtot > 0) {
                unsigned base = 0;
                if (lane == 31) base = atomicAdd(&count, (unsigned) wtot);
                base = __shfl_sync(0xffffffffu, base, 31);
                full = base + (unsigned) wtot > (unsigned) (VLIST - 4 * step);
                base += (unsigned) (pre - cnt);
                if (cm0 != 0u) list[base++] = (cm0 << 24) | (uint32_t) (4 * r4 + 0);
                if (cm1 != 0u) list[base++] = (cm1 << 24) | (uint32_t) (4 * r4 + 1);
                if (cm2 != 0u) list[base++] = (cm2 << 24) | (uint32_t) (4 * r4 + 2);
                if (cm3 != 0u) list[base++] = (cm3 << 24) | (uint32_t) (4 * r4 + 3);
            }
            if (__syncthreads_or(full) || Striped || i0 + gridDim.x * step >= n4) {
                const unsigned n = count;
                const unsigned ng = (n + 15u) >> 4;
                for (unsigned grp = 0u; grp < ng; ++grp)
                    mx_rescore_group16<N_IN>(w, x_u32, y, ld_y, c0, sc, list, grp, n, tid, s_part);
                // Only a multi-pass scan reuses the list. Even an empty list needs all
                // warps to finish reading count before its reset.
                if constexpr (!Striped) {
                    __syncthreads();
                    if (tid == 0) count = 0u;
                    __syncthreads();
                }
            }
        }
    }
}

template <int N_IN>
constexpr size_t vscore_wide_smem(int ncols) {
    return (size_t) ((ncols + 7) / 8) * (size_t) v_xblk(N_IN) * 4 * sizeof(uint2);
}
static_assert(vscore_wide_smem<4096>(kMxVheadMaxCols) +
                  sizeof(float) * (v_warps(4096) * 16 * 9 + kMxVheadMaxCols * 16) + 64 <=
                  99u * 1024u,
              "max wide-score total smem must fit within sm_120's 99 KiB opt-in limit");

int cur_device() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        basalt::log::error("basalt", "mx_vhead: device %d out of range", dev);
        std::abort();
    }
    return dev;
}

std::mutex& vhead_mutex() {
    static std::mutex m;
    return m;
}

template <int N_IN>
int vscore_grid(int n_out) {
    static std::atomic<int> grid_max[64];
    const int dev = cur_device();
    int gm = grid_max[dev].load(std::memory_order_acquire);
    if (gm == 0) {
        int sms = 0, per_sm = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, mx_vscore_kernel<N_IN, 8>, v_warps(N_IN) * WARP, 0);
        gm = (sms > 0 ? sms : 1) * (per_sm > 0 ? per_sm : 1);
        grid_max[dev].store(gm, std::memory_order_release);
    }
    const int tiles = n_out / 16;
    return tiles < gm ? tiles : gm;
}

template <int N_IN, int NC>
void vscore_launch(const void* proxy, const void* x, float* y, int n_out, int64_t ld_y, VScratch* vs,
                   const int* col_from, cudaStream_t s, float depth) {
    const unsigned grid = (unsigned) vscore_grid<N_IN>(n_out);
    const uint4* wq = (const uint4*) proxy;
    const uint4* sc = (const uint4*) ((const char*) proxy + vlevels_bytes(N_IN, n_out));
    launch_pdl(mx_vscore_kernel<N_IN, NC>, dim3(grid), dim3(v_warps(N_IN) * WARP), 0, s, wq, sc, (const Q81Block*) x, y,
               n_out, vs, col_from, ld_y, depth);
}

template <int N_IN>
void vscore_wide_launch(const void* proxy, const void* x, float* y, int n_out, int64_t ld_y, int ncols,
                        VScratch* vs, const int* col_from, cudaStream_t s, float depth) {
    const unsigned grid = (unsigned) vscore_grid<N_IN>(n_out);
    const uint4* wq = (const uint4*) proxy;
    const uint4* sc = (const uint4*) ((const char*) proxy + vlevels_bytes(N_IN, n_out));
    launch_pdl(mx_vscore_wide_kernel<N_IN>, dim3(grid), dim3(v_warps(N_IN) * WARP), vscore_wide_smem<N_IN>(ncols), s, wq,
               sc, (const Q81Block*) x, y, n_out, ncols, vs, col_from, ld_y, depth);
}

int sm_count() {
    static std::atomic<int> sms[64];
    const int dev = cur_device();
    int n = sms[dev].load(std::memory_order_acquire);
    if (n == 0) {
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        if (n <= 0) n = 1;
        sms[dev].store(n, std::memory_order_release);
    }
    return n;
}

template <int N_IN>
void vscore_dispatch(const void* proxy, const void* x_q8_1, float* y, int n_out, int64_t ld_y, int ncols,
                     VScratch* vs, const int* col_from, cudaStream_t s, float depth) {
    static std::atomic<bool> ready[64];
    const int dev = cur_device();
    if (!ready[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(vhead_mutex());
        if (!ready[dev].load(std::memory_order_relaxed)) {
            const cudaError_t we = cudaFuncSetAttribute(
                mx_vscore_wide_kernel<N_IN>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int) vscore_wide_smem<N_IN>(kMxVheadMaxCols));
            if (we != cudaSuccess) {
                basalt::log::error("basalt", "mx_vhead: shared-memory opt-in failed: %s", cudaGetErrorString(we));
                std::abort();
            }
            ready[dev].store(true, std::memory_order_release);
        }
    }
    switch (ncols) {
        case 1: vscore_launch<N_IN, 1>(proxy, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth); break;
        case 2: vscore_launch<N_IN, 2>(proxy, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth); break;
        case 3: vscore_launch<N_IN, 3>(proxy, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth); break;
        case 4: vscore_launch<N_IN, 4>(proxy, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth); break;
        case 5: vscore_launch<N_IN, 5>(proxy, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth); break;
        case 6: vscore_launch<N_IN, 6>(proxy, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth); break;
        case 7: vscore_launch<N_IN, 7>(proxy, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth); break;
        case 8: vscore_launch<N_IN, 8>(proxy, x_q8_1, y, n_out, ld_y, vs, col_from, s, depth); break;
        default: vscore_wide_launch<N_IN>(proxy, x_q8_1, y, n_out, ld_y, ncols, vs, col_from, s, depth); break;
    }
}

template <int N_IN>
void vrescore_launch(const void* weights, const void* x_q8_1, float* y, int n_out, int64_t ld_y, int ncols,
                     const VScratch* vs, const int* col_from, cudaStream_t s) {
    const int sms = sm_count();
    if constexpr (N_IN == 3072) {
        const int blocks = 4 * sms;
        if (ncols >= 2 && ncols <= 4 && !col_from && n_out / 4 <= blocks * VRESCORE) {
            launch_pdl(mx_vrescore_kernel<N_IN, true>, dim3((unsigned) blocks), dim3(VRESCORE), 0, s,
                       (const uint8_t*) weights, (const uint32_t*) x_q8_1, y, n_out, ncols, vs, col_from, ld_y);
            return;
        }
    }
    launch_pdl(mx_vrescore_kernel<N_IN>, dim3((unsigned) (2 * sms)), dim3(VRESCORE), 0, s,
               (const uint8_t*) weights, (const uint32_t*) x_q8_1, y, n_out, ncols, vs, col_from, ld_y);
}

template <int N_IN>
void vproxy_pack_dispatch(const void* mxfp8_rows, int64_t n, void* proxy, cudaStream_t s) {
    cudaMemsetAsync(proxy, 0, vlevels_bytes(N_IN, n), s);
    const int64_t total = n * v_xblk(N_IN);
    mx_vproxy_pack_kernel<N_IN><<<(unsigned) ((total + 127) / 128), 128, 0, s>>>(
        (const uint8_t*) mxfp8_rows, n, (uint32_t*) proxy, (__half*) ((char*) proxy + vlevels_bytes(N_IN, n)));
}


// Preserve the primary kernel's disjoint groups, including the last partial group.
// Per-shard estimates have already been written, but neither local cutoff is used.
__global__ void recut_proxy(const float* y, int n_out, int NC, VScratch* vs, float depth, int primary_grid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int WARPS = 4;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_tiles = n_out / 16, chunk = max(1, n_tiles / VTARGET), ocol = tid >> 4;
    float vmax = __int_as_float(0xff800000);
    // Each CTA reproduces one whole histogram chunk of the original
    // persistent scan. Keep the primary grid stride, even for the short tail.
    int first = (blockIdx.x / primary_grid) * (chunk * primary_grid) + blockIdx.x % primary_grid;
    for (int j = 0, tile = first; j < chunk && tile < n_tiles; ++j, tile += primary_grid) {
        if (ocol < NC) vmax = fmaxf(vmax, y[(size_t) ocol * n_out + 16 * tile + (tid & 15)]);
    }
    if (first < n_tiles) emit_vscore_max<4>(vmax, lane, ocol, vs);
    __shared__ bool last;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicInc(&vs->done_score, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int c = warp; c < NC; c += WARPS) {
        unsigned v[VHIST / 32], tot[VHIST / 32];
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0, top_v = 0;
        int row = -1, top = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (row < 0) {
                if (top < 0 && tot[i] > 0) { top = i; top_v = v[i]; }
                if (run + tot[i] >= (unsigned) VKEEP) { row = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (row >= 0) {
            unsigned suf = row_v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= (unsigned) VKEEP);
            bin = row * 32 + 31 - __clz((int) m);
        }
        if (depth > 0.0f && bin > 0) {   // every row within `depth` of the best one too
            const int best = top * 32 + 31 - __clz((int) __ballot_sync(0xffffffffu, top_v > 0u));
            bin = min(bin, max(0, best - (int) ((depth + VDEPTH_DELTA - VDELTA) * VBIN)));
        }
        if (lane == 0)
            vs->thr[c] = bin > 0 ? (float) (bin - VHIST / 2) / VBIN - VDELTA : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
#endif
}
constexpr bool supported_width(int n_in) { return n_in == 2048 || n_in == 3072 || n_in == 4096; }

}  // namespace

size_t mx_vproxy_bytes(int n_in, int64_t n) {
    if (!supported_width(n_in) || n <= 0 || n % 16 != 0) return 0;
    return vlevels_bytes(n_in, n) + vtiles(n) * (size_t) v_quads(n_in) * 8 * 16;
}

void mx_vproxy_pack(const void* mxfp8_rows, int n_in, int64_t n, void* proxy, void* stream) {
    if (!supported_width(n_in) || n <= 0 || n % 16 != 0) {
        basalt::log::error("basalt", "mx_vproxy_pack: unsupported shape (n_in %d, rows %lld)", n_in, (long long) n);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) vproxy_pack_dispatch<2048>(mxfp8_rows, n, proxy, s);
    else if (n_in == 3072) vproxy_pack_dispatch<3072>(mxfp8_rows, n, proxy, s);
    else vproxy_pack_dispatch<4096>(mxfp8_rows, n, proxy, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "mx_vproxy_pack: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

size_t mx_vhead_scratch_bytes() { return sizeof(VScratch); }

bool mx_vhead_supported(int n_in, int n_out, int ncols) {
    return supported_width(n_in) && n_out > 0 && n_out % 16 == 0 && n_out <= (1 << 18) && ncols >= 1 &&
           ncols <= kMxVheadMaxCols;
}

namespace {

// The shape both stages accept: false (logged) otherwise.  `ld`: ld_y resolved (0: n_out).
bool vhead_args(const char* what, const void* w, const void* x_q8_1, const float* y, int n_in, int n_out, int ncols,
                const void* scratch, int64_t ld_y, int64_t& ld) {
    ld = ld_y == 0 ? (int64_t) n_out : ld_y;
    // the rescoring pass reads each column's approximate logits as float4: a 16-byte aligned y and a stride of 4 floats
    if (mx_vhead_supported(n_in, n_out, ncols) && w && x_q8_1 && y && scratch && ld >= n_out && ld % 4 == 0 &&
        (reinterpret_cast<uintptr_t>(y) & 15) == 0)
        return true;
    basalt::log::error("basalt", "%s: unsupported shape (n_in %d, n_out %d, ld_y %lld, ncols %d)", what, n_in, n_out,
                       (long long) ld_y, ncols);
    return false;
}

void vhead_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void mx_vhead_slab(const void* proxy, int total, int start, const void* x, float* out, int rows, int pitch,
                   int cols, void* scratch, void* stream) {
    const auto* wq = (const uint4*)((const char*)proxy + (size_t)start * 768);
    const auto* sc = (const uint4*)((const char*)proxy + (size_t)total * 768 + (size_t)start * 192);
    const unsigned grid = vscore_grid<3072>(rows);
    const auto st = (cudaStream_t) stream;
#define PEER_VS(N) launch_pdl(mx_vscore_kernel<3072, N>, dim3(grid), dim3(256), 0, st, wq, sc, (const Q81Block*)x, out, rows, (VScratch*)scratch, (const int*)nullptr, (int64_t)pitch, 0.f)
    switch (cols) {
        case 1: PEER_VS(1); break;
        case 2: PEER_VS(2); break;
        case 3: PEER_VS(3); break;
        case 4: PEER_VS(4); break;
    }
#undef PEER_VS
    vhead_check("peer score");
}
void mx_vhead_recut(const float* out, int rows, int cols, void* scratch, float depth, void* stream) {
    const int g = vscore_grid<3072>(rows), tiles = rows / 16;
    const int per = g * std::max(1, tiles / VTARGET);
    recut_proxy<<<g * ((tiles + per - 1) / per),128,0,(cudaStream_t)stream>>>(out, rows, cols, (VScratch*)scratch, depth,g);
    vhead_check("peer histogram");
}

void mx_vhead_score(const void* proxy, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* scratch,
                    void* stream, const int* col_from, int64_t ld_y, float depth) {
    int64_t ld = 0;
    if (!vhead_args("mx_vhead_score", proxy, x_q8_1, y, n_in, n_out, ncols, scratch, ld_y, ld)) std::exit(1);
    const auto s = (cudaStream_t) stream;
    VScratch* vs = (VScratch*) scratch;
    if (n_in == 2048) vscore_dispatch<2048>(proxy, x_q8_1, y, n_out, ld, ncols, vs, col_from, s, depth);
    else if (n_in == 3072) vscore_dispatch<3072>(proxy, x_q8_1, y, n_out, ld, ncols, vs, col_from, s, depth);
    else vscore_dispatch<4096>(proxy, x_q8_1, y, n_out, ld, ncols, vs, col_from, s, depth);
    vhead_check("mx_vhead_score");
}

float* mx_vhead_cutoffs(void* scratch) { return static_cast<VScratch*>(scratch)->thr; }

void mx_vhead_rescore(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* scratch,
                      void* stream, const int* col_from, int64_t ld_y) {
    int64_t ld = 0;
    if (!vhead_args("mx_vhead_rescore", weights, x_q8_1, y, n_in, n_out, ncols, scratch, ld_y, ld)) std::exit(1);
    const auto s = (cudaStream_t) stream;
    const VScratch* vs = (const VScratch*) scratch;
    if (n_in == 2048) vrescore_launch<2048>(weights, x_q8_1, y, n_out, ld, ncols, vs, col_from, s);
    else if (n_in == 3072) vrescore_launch<3072>(weights, x_q8_1, y, n_out, ld, ncols, vs, col_from, s);
    else vrescore_launch<4096>(weights, x_q8_1, y, n_out, ld, ncols, vs, col_from, s);
    vhead_check("mx_vhead_rescore");
}

void mx_vhead(const void* proxy, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
              void* scratch, void* stream, const int* col_from, int64_t ld_y, float depth) {
    if (!weights) {
        basalt::log::error("basalt", "mx_vhead: no head weights");
        std::exit(1);
    }
    mx_vhead_score(proxy, x_q8_1, y, n_in, n_out, ncols, scratch, stream, col_from, ld_y, depth);
    mx_vhead_rescore(weights, x_q8_1, y, n_in, n_out, ncols, scratch, stream, col_from, ld_y);
}

}  // namespace basalt::kernels
