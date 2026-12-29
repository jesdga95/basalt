// src/kernels/cuda/head_topk_screen.cu - two-stage 2-bit tensor-core draft screen for head_topk (see head_topk.hpp).
//
// Reuses head_proxy.cuh's 2-bit copy layout and q80_screen.cu's multi-column m16n8k32.u8.s8 scoring pattern: streams
// the 2-bit copy of the listed draft vocabulary once per chunk of up to 32 columns, then rescores each column's
// near-best candidates (up to 128) exactly against the i8p bit-plane head (i8p.cuh).
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/i8p.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "kernels/cuda/sm_count_cache.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels::head_topk {
namespace {

constexpr int kBpr = kHidden / 32;
constexpr int kMaxChunkCols = 32;
constexpr int kTopPer = 8;
constexpr int kTopCand = 128;
constexpr float kTopWide = 12.0f;

struct Map {
    int first, block, per;
    __device__ __forceinline__ int row(int c) const {
        const int g = first + c;
        return (g / per) * block + (block - per) + g % per;
    }
};

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "head_topk screen: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

int sm_count() {
    static SmCountCache<64> cache;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 1;
    }
    return cache.get(dev, [](int d, int& out) {
        if (cudaDeviceGetAttribute(&out, cudaDevAttrMultiProcessorCount, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    });
}

// One thread per 32-weight group: fit the i8p row's dequantized values into the 2-bit copy (head_proxy.cuh).
__global__ void __launch_bounds__(128) head_topk_screen_pack_kernel(const uint8_t* __restrict__ planes,
                                                                    const float* __restrict__ row_scales,
                                                                    const int32_t* __restrict__ row_ids, int64_t row0,
                                                                    int64_t n, uint4* __restrict__ wq,
                                                                    uint16_t* __restrict__ sc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * kBpr) return;
    const int64_t row = row0 + i / kBpr;
    const int g = (int) (i % kBpr);
    const int64_t wr = row_ids != nullptr ? (int64_t) row_ids[row] : row;
    if (wr < 0) return;
    i8p::Block blk;
    blk.nib = *reinterpret_cast<const uint4*>(planes + i8p::nib_at((int) wr, g));
    blk.top = *reinterpret_cast<const uint2*>(planes + i8p::top_at((int) wr, g));
    blk.low = *reinterpret_cast<const uint2*>(planes + i8p::low_at((int) wr, g));
    uint32_t q[8];
    i8p::codes(blk, q);
    const float s = row_scales[wr];
    float w[32];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t word = q[k];
        w[4 * k + 0] = s * (float) (int8_t) (word & 0xffu);
        w[4 * k + 1] = s * (float) (int8_t) ((word >> 8) & 0xffu);
        w[4 * k + 2] = s * (float) (int8_t) ((word >> 16) & 0xffu);
        w[4 * k + 3] = s * (float) (int8_t) ((word >> 24) & 0xffu);
    }
    px::pack_group<kHidden, true>(w, row, g, wq, sc);
}

// One block of 256 threads per column: quantize the column's BF16 row into 64 X81 blocks (4 threads per 32-value block).
__global__ void __launch_bounds__(256) head_topk_quant_bf16_kernel(const __nv_bfloat16* x, Map map, px::X81* __restrict__ out) {
    const int c = (int) blockIdx.x, tid = (int) threadIdx.x, b = tid >> 2, q4 = tid & 3;
    pdl_wait();
    pdl_launch_dependents();
    const uint4 raw = *reinterpret_cast<const uint4*>(x + (int64_t) map.row(c) * kHidden + b * 32 + q4 * 8);
    const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    const float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    const float f[8] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y};
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float d = amax / 127.0f, inv = d > 0.0f ? 1.0f / d : 0.0f;
    int q[8];
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = max(-127, min(127, __float2int_rn(f[i] * inv)));
        sum += q[i];
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    const uint32_t w0 = (uint32_t) (uint8_t) q[0] | ((uint32_t) (uint8_t) q[1] << 8) | ((uint32_t) (uint8_t) q[2] << 16) |
                        ((uint32_t) (uint8_t) q[3] << 24);
    const uint32_t w1 = (uint32_t) (uint8_t) q[4] | ((uint32_t) (uint8_t) q[5] << 8) | ((uint32_t) (uint8_t) q[6] << 16) |
                        ((uint32_t) (uint8_t) q[7] << 24);
    px::X81* dst = out + (size_t) c * kBpr + b;
    uint32_t* qdst = reinterpret_cast<uint32_t*>(dst->qs);
    qdst[q4 * 2] = w0;
    qdst[q4 * 2 + 1] = w1;
    if (q4 == 0) dst->ds = __halves2half2(__float2half(d), __float2half(d * (float) sum));
}

// Persistent 2-bit multi-column scoring on int8 tensor cores (m16n8k32.u8.s8): reads the 2-bit copy once for up to
// 8 * kGroups columns and keeps each 32-row tile's best kTopPer candidates per column.
template <int kGroups>
__global__ void __launch_bounds__(128) head_topk_screen_score_kernel(const uint4* __restrict__ wq,
                                                                     const uint32_t* __restrict__ sc, const px::X81* x,
                                                                     const int32_t* row_ids, int nc, int n_rows,
                                                                     int n_tiles, float2* __restrict__ cand) {
    constexpr int kCols = 8 * kGroups, kNw4 = px::nw4(kHidden), NW = kNw4 / 4;
    static_assert(kHidden % 256 == 0 && kBpr <= 128);
    __shared__ __align__(16) float xs[kBpr][kCols], xdd[kBpr][kCols];
    __shared__ float red[4][kCols][32];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int tile = (int) blockIdx.x;
    uint4 w[NW];
    uint32_t s[NW];
    if (tile < n_tiles) {
        const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            w[j] = __ldcs(wq + base + (size_t) j * 32);
            s[j] = __ldcs(sc + base + (size_t) j * 32);
        }
    }
    pdl_wait();
    for (int i = tid; i < nc * kBpr; i += 128) {
        const int c = i / kBpr, b = i % kBpr;
        const int* q = reinterpret_cast<const int*>(x[c * kBpr + b].qs);
        int sum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
        const float d8 = __low2float(x[c * kBpr + b].ds);
        xdd[b][c] = d8;
        xs[b][c] = d8 * (float) sum;
    }
    for (int i = tid + nc * kBpr; i < kCols * kBpr; i += 128) {
        const int c = i / kBpr, b = i % kBpr;
        xdd[b][c] = 0.0f;
        xs[b][c] = 0.0f;
    }
    __syncthreads();
    const int r = lane >> 2, t = lane & 3;
    for (; tile < n_tiles; tile += (int) gridDim.x) {
        uint4 wn[NW];
        uint32_t sn[NW];
        const bool more = tile + (int) gridDim.x < n_tiles;
        if (more) {
            const size_t base = ((size_t) (tile + (int) gridDim.x) * kNw4 + warp * NW) * 32 + lane;
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                wn[j] = __ldcs(wq + base + (size_t) j * 32);
                sn[j] = __ldcs(sc + base + (size_t) j * 32);
            }
        }
        float acc[kGroups][2][2][2];
#pragma unroll
        for (int cg = 0; cg < kGroups; ++cg)
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int i = 0; i < 2; ++i) acc[cg][mi][i][0] = acc[cg][mi][i][1] = 0.0f;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int w4 = warp * NW + j;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int g = 2 * w4 + h;
                const uint32_t wa = h ? w[j].z : w[j].x, wb = h ? w[j].w : w[j].y;
                uint32_t a[2][4];
                float sg[2][2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int src = 16 * mi + 8 * i + r;
                        const uint32_t v0 = __shfl_sync(0xffffffffu, wa, src), v1 = __shfl_sync(0xffffffffu, wb, src);
                        a[mi][i] = (v0 >> (2 * t)) & 0x03030303u;
                        a[mi][2 + i] = (v1 >> (2 * t)) & 0x03030303u;
                        const uint32_t sw = __shfl_sync(0xffffffffu, s[j], src);
                        sg[mi][i] = __half2float(__ushort_as_half((unsigned short) (h ? (sw >> 16) : (sw & 0xffff))));
                    }
#pragma unroll
                for (int cg = 0; cg < kGroups; ++cg) {
                    const int col = cg * 8 + r;
                    int bw0 = 0, bw1 = 0;
                    if (col < nc) {
                        const int* q = reinterpret_cast<const int*>(x[col * kBpr + g].qs);
                        bw0 = q[t];
                        bw1 = q[4 + t];
                    }
                    const float2 dd = *reinterpret_cast<const float2*>(&xdd[g][cg * 8 + 2 * t]);
                    const float2 xx = *reinterpret_cast<const float2*>(&xs[g][cg * 8 + 2 * t]);
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                     : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                                     : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(bw0), "r"(bw1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                                     : "+r"(d0), "+r"(d1) : "r"(a[mi][0]), "r"(bw0));
                        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                                     : "+r"(d2), "+r"(d3) : "r"(a[mi][1]), "r"(bw0));
                        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                                     : "+r"(d0), "+r"(d1) : "r"(a[mi][2]), "r"(bw1));
                        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                                     : "+r"(d2), "+r"(d3) : "r"(a[mi][3]), "r"(bw1));
#endif
                        acc[cg][mi][0][0] += sg[mi][0] * (dd.x * (float) d0 - 1.5f * xx.x);
                        acc[cg][mi][0][1] += sg[mi][0] * (dd.y * (float) d1 - 1.5f * xx.y);
                        acc[cg][mi][1][0] += sg[mi][1] * (dd.x * (float) d2 - 1.5f * xx.x);
                        acc[cg][mi][1][1] += sg[mi][1] * (dd.y * (float) d3 - 1.5f * xx.y);
                    }
                }
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc)
#pragma unroll
                    for (int cg = 0; cg < kGroups; ++cg)
                        red[warp][cg * 8 + 2 * t + cc][16 * mi + 8 * i + r] = acc[cg][mi][i][cc];
        __syncthreads();
        const int row = tile * 32 + lane;
        const int32_t id = (row_ids != nullptr && row < n_rows) ? row_ids[row] : row;
        const float ninf = __int_as_float(0xff800000);
        for (int c = warp; c < nc; c += 4) {
            float v = (row < n_rows && id >= 0) ? (red[0][c][lane] + red[1][c][lane] + red[2][c][lane] + red[3][c][lane]) : ninf;
            float2* out = cand + ((size_t) c * n_tiles + tile) * kTopPer;
            int rank = 0;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float vj = __shfl_sync(0xffffffffu, v, j);
                rank += (vj > v) || (vj == v && j < lane);
            }
            const int nf = __popc(__ballot_sync(0xffffffffu, v > ninf));
            if (v > ninf && rank < kTopPer) out[rank] = make_float2(v, __int_as_float(row));
            if (lane < kTopPer && lane >= nf) out[lane] = make_float2(ninf, __int_as_float(tile * 32));
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NW; ++j) { w[j] = more ? wn[j] : w[j]; s[j] = more ? sn[j] : s[j]; }
    }
}

struct ExactShared {
    float wmax[16];
    int list[kTopCand];
    int32_t id[kTopCand];
    float ex[kTopCand];
    int cnt;
    int hist[256];
    unsigned long long want;
    int need;
};

__device__ __forceinline__ void load_i8p_row(const uint8_t* __restrict__ w, int row, int lane, i8p::Block (&b)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int blk = lane + 32 * i;
        b[i].nib = __ldg(reinterpret_cast<const uint4*>(w + i8p::nib_at(row, blk)));
        b[i].top = __ldg(reinterpret_cast<const uint2*>(w + i8p::top_at(row, blk)));
        b[i].low = __ldg(reinterpret_cast<const uint2*>(w + i8p::low_at(row, blk)));
    }
}

__device__ __forceinline__ float dot_i8p_f32(const i8p::Block (&b)[2], const float* sx, int lane) {
    uint32_t q[2][8];
    i8p::codes(b[0], q[0]);
    i8p::codes(b[1], q[1]);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float* xp = sx + (lane + 32 * i) * 32;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t w = q[i][k];
            acc = fmaf((float) (int8_t) (w & 0xffu), xp[4 * k + 0], acc);
            acc = fmaf((float) (int8_t) ((w >> 8) & 0xffu), xp[4 * k + 1], acc);
            acc = fmaf((float) (int8_t) ((w >> 16) & 0xffu), xp[4 * k + 2], acc);
            acc = fmaf((float) (int8_t) ((w >> 24) & 0xffu), xp[4 * k + 3], acc);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    return acc;
}

// One block of 512 threads per column: selects up to kTopCand near-best candidates by deterministic radix select,
// rescores them exactly against the i8p bit-plane head and BF16 activations, and writes the best kTop entries.
__global__ void __launch_bounds__(512) head_topk_screen_exact_kernel(const __nv_bfloat16* x, Map map,
                                                                     const uint8_t* __restrict__ planes,
                                                                     const float* __restrict__ row_scales,
                                                                     const int32_t* row_ids, int n_tiles,
                                                                     const float2* __restrict__ cand_all,
                                                                     float* __restrict__ out_all, int stride) {
    __shared__ __align__(16) float sx[kHidden];
    __shared__ ExactShared f;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, col = (int) blockIdx.x;
    const float2* cand = cand_all + (size_t) col * n_tiles * kTopPer;
    float* out = out_all + (int64_t) map.row(col) * stride;
    const float ninf = __int_as_float(0xff800000);
    pdl_wait();
    if (tid == 0) f.cnt = 0;
    {
        const uint2 raw = *reinterpret_cast<const uint2*>(x + (int64_t) map.row(col) * kHidden + tid * 4);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        sx[tid * 4 + 0] = a.x; sx[tid * 4 + 1] = a.y; sx[tid * 4 + 2] = b.x; sx[tid * 4 + 3] = b.y;
    }
    const int nc = n_tiles * kTopPer;
    float m = ninf;
    for (int i = tid; i < nc; i += 512) m = fmaxf(m, __ldcg(&cand[i].x));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) f.wmax[warp] = m;
    __syncthreads();
    m = f.wmax[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) m = fmaxf(m, f.wmax[i]);
    const float lo = m - kTopWide;
    int total = 0;
    if (m > ninf) {
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldcg(&cand[i]);
            if (c.x > ninf && c.x >= lo) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < kTopCand) f.list[p] = __float_as_int(c.y);
            }
        }
        __syncthreads();
        total = f.cnt;
    }
    if (total > kTopCand) {
        if (tid == 0) { f.want = 0ull; f.need = kTopCand; }
        unsigned long long mask = 0ull;
        for (int shift = 56; shift >= 0; shift -= 8) {
            if (tid < 256) f.hist[tid] = 0;
            __syncthreads();
            const unsigned long long want = f.want;
            const int need = f.need;
            for (int i = tid; i < nc; i += 512) {
                const float2 c = __ldcg(&cand[i]);
                if (!(c.x > ninf && c.x >= lo)) continue;
                const unsigned long long key = px::cand_key(c);
                if ((key & mask) == want) atomicAdd(&f.hist[(int) ((key >> shift) & 255u)], 1);
            }
            __syncthreads();
            if (warp == 0) {
                int b[8], sum = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) { b[j] = f.hist[255 - 8 * lane - j]; sum += b[j]; }
                int incl = sum;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int v = __shfl_up_sync(0xffffffffu, incl, o);
                    if (lane >= o) incl += v;
                }
                const int excl = incl - sum;
                if (excl < need && incl >= need) {
                    int a = excl, j = 0;
                    while (a + b[j] < need) a += b[j++];
                    f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                    f.need = need - a;
                }
            }
            mask |= 255ull << shift;
            __syncthreads();
        }
        const unsigned long long kth = f.want;
        if (tid == 0) f.cnt = 0;
        __syncthreads();
        for (int i = tid; i < nc; i += 512) {
            const float2 c = __ldcg(&cand[i]);
            if (c.x > ninf && c.x >= lo && px::cand_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < kTopCand) f.list[p] = __float_as_int(c.y);
            }
        }
        __syncthreads();
    }
    const int n = total < kTopCand ? total : kTopCand;
    if (n > 0) {
        auto head_row_of = [&](int c) {
            const int pos = f.list[c];
            return row_ids != nullptr ? max(row_ids[pos], 0) : pos;
        };
        i8p::Block cur[2], nxt[2];
        if (warp < n) load_i8p_row(planes, head_row_of(warp), lane, cur);
        for (int c = warp; c < n; c += 16) {
            if (c + 16 < n) load_i8p_row(planes, head_row_of(c + 16), lane, nxt);
            const int wr = head_row_of(c);
            const float sc = dot_i8p_f32(cur, sx, lane) * __ldg(row_scales + wr);
            if (lane == 0) { f.ex[c] = isfinite(sc) ? sc : ninf; f.id[c] = wr; }
            cur[0] = nxt[0]; cur[1] = nxt[1];
        }
    }
    __syncthreads();
    if (tid < 2) out[tid] = 0.0f;
    if (tid < n) {
        const float v = f.ex[tid];
        const int32_t rid = f.id[tid];
        int rank = 0;
        for (int j = 0; j < n; ++j) rank += f.ex[j] > v || (f.ex[j] == v && f.id[j] < rid);
        if (rank < kTop) {
            reinterpret_cast<int32_t*>(out)[2 + 2 * rank] = rid;
            out[3 + 2 * rank] = v;
        }
    }
    for (int j = n + tid; j < kTop; j += 512) {
        reinterpret_cast<int32_t*>(out)[2 + 2 * j] = -1;
        out[3 + 2 * j] = ninf;
    }
}

size_t x81_bytes(int cols) { return (((size_t) cols * kBpr * sizeof(px::X81)) + 255u) & ~(size_t) 255u; }

}  // namespace

size_t screen_bytes(int64_t rows) { return px::bytes(rows, kHidden); }

size_t screen_scratch_bytes(int64_t rows, int max_columns) {
    const int nc = std::min(std::max(max_columns, 1), kMaxChunkCols);
    return x81_bytes(nc) + (size_t) nc * (size_t) px::tiles(rows) * kTopPer * sizeof(float2);
}

void screen_pack(const uint8_t* planes, const float* row_scales, const int32_t* row_ids, int64_t row0, int64_t n,
                 void* screen, int64_t n_cap, void* stream) {
    if (n <= 0 || row0 < 0 || row0 + n > n_cap) return;
    const int64_t total = n * kBpr;
    head_topk_screen_pack_kernel<<<(unsigned) ((total + 127) / 128), 128, 0, (cudaStream_t) stream>>>(
        planes, row_scales, row_ids, row0, n, static_cast<uint4*>(screen), px::scales(screen, n_cap, kHidden));
    check("screen_pack");
}

void run_screened(const uint16_t* x, int columns, int block, int per, const void* screen, const uint8_t* planes,
                  const float* row_scales, const int32_t* row_ids, int64_t rows, float* out, int stride, void* scratch,
                  void* stream) {
    if (columns <= 0 || rows <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const int n_tiles = (int) px::tiles(rows);
    const int grid = std::min(sm_count() * 4, n_tiles);
    const uint4* wq = static_cast<const uint4*>(screen);
    const uint32_t* sc = reinterpret_cast<const uint32_t*>(px::scales(const_cast<void*>(screen), rows, kHidden));
    const auto* xbf = reinterpret_cast<const __nv_bfloat16*>(x);
    for (int first = 0; first < columns; first += kMaxChunkCols) {
        const int nc = std::min(kMaxChunkCols, columns - first);
        const Map map{first, block, per};
        auto* x81 = static_cast<px::X81*>(scratch);
        auto* cand = reinterpret_cast<float2*>(static_cast<uint8_t*>(scratch) + x81_bytes(nc));
        launch_pdl(head_topk_quant_bf16_kernel, dim3((unsigned) nc), dim3(256), 0, s, xbf, map, x81);
        if (nc <= 8)
            launch_pdl(head_topk_screen_score_kernel<1>, dim3((unsigned) grid), dim3(128), 0, s, wq, sc, (const px::X81*) x81,
                       row_ids, nc, (int) rows, n_tiles, cand);
        else if (nc <= 16)
            launch_pdl(head_topk_screen_score_kernel<2>, dim3((unsigned) grid), dim3(128), 0, s, wq, sc, (const px::X81*) x81,
                       row_ids, nc, (int) rows, n_tiles, cand);
        else
            launch_pdl(head_topk_screen_score_kernel<4>, dim3((unsigned) grid), dim3(128), 0, s, wq, sc, (const px::X81*) x81,
                       row_ids, nc, (int) rows, n_tiles, cand);
        launch_pdl(head_topk_screen_exact_kernel, dim3((unsigned) nc), dim3(512), 0, s, xbf, map, planes, row_scales,
                   row_ids, n_tiles, (const float2*) cand, out, stride);
    }
    check("run_screened");
}

}  // namespace basalt::kernels::head_topk
