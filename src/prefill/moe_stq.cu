// src/prefill/moe_stq.cu - see include/basalt/prefill/moe_stq.hpp.
#include "basalt/prefill/moe_stq.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace basalt::prefill::stq {
namespace {

namespace bk = basalt::kernels;

constexpr int kHad = 128;
constexpr int kKWarps = 4;

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill stq: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

int current_device_sm_count() {
    static std::atomic<int> cache[32]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return 70;
    int n = cache[dev].load(std::memory_order_relaxed);
    if (n <= 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && attr > 0) {
            n = attr;
            cache[dev].store(n, std::memory_order_relaxed);
        } else {
            n = 70;
        }
    }
    return n;
}

struct TileWork {
    int32_t ex;
    int32_t row0;
    int32_t local_row0;
    int32_t n_tok;
};

struct BatchParam {
    int n;
    int t_tile;
    Expert ex[kMaxGroup];
    int32_t row0[kMaxGroup];
    int32_t n_rows[kMaxGroup];
};
static_assert(sizeof(BatchParam) <= 3840, "BatchParam must stay under the CUDA by-value parameter limit");

struct ScratchView {
    Expert* descs = nullptr;
    TileWork* work = nullptr;
    __half* hi = nullptr;
    float* inv = nullptr;
    float* u = nullptr;
};

struct Carve {
    uintptr_t base = 0;
    size_t at = 0;
    template<class T>
    T* take(size_t n) {
        at = (at + 255u) & ~(size_t) 255u;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

size_t max_tiles_for(int64_t cap_rows, int max_group, int t_tile) noexcept {
    return (size_t) ((cap_rows + t_tile - 1) / t_tile) + (size_t) max_group;
}

ScratchView carve_scratch(void* base, int64_t cap_rows, int max_group, int64_t n_embd, int64_t n_ff, size_t* bytes_out) {
    Carve c{reinterpret_cast<uintptr_t>(base), 0};
    ScratchView v;
    const size_t work_cap = max_tiles_for(cap_rows, max_group, 8);
    size_t t_slots = max_tiles_for(cap_rows, max_group, 8) * 8u;
    t_slots = std::max(t_slots, max_tiles_for(cap_rows, max_group, 16) * 16u);
    t_slots = std::max(t_slots, max_tiles_for(cap_rows, max_group, 32) * 32u);
    t_slots = std::max(t_slots, max_tiles_for(cap_rows, max_group, 64) * 64u);
    const size_t hi_w = (size_t) std::max<int64_t>(2 * n_embd, n_ff);
    const size_t inv_w = hi_w / (size_t) kHad;
    const size_t u_w = (size_t) std::max<int64_t>(2 * n_ff, n_embd);
    v.descs = c.take<Expert>((size_t) max_group);
    v.work = c.take<TileWork>(work_cap);
    v.hi = c.take<__half>(t_slots * hi_w);
    v.inv = c.take<float>(t_slots * inv_w);
    v.u = c.take<float>((size_t) cap_rows * u_w);
    if (bytes_out) *bytes_out = c.at;
    return v;
}

// ---- Device primitives --------------------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t pair_bits_rot3(uint32_t cw, uint32_t mult, uint32_t mask0, uint32_t mask1_rot3) {
    const uint32_t product = cw * mult;
    const uint32_t h0 = product & mask0;
    const uint32_t h1 = __funnelshift_l(product, product, 3) & mask1_rot3;
    const uint32_t lo = __byte_perm(h0, h1, 0x5410);
    const uint32_t hi = __byte_perm(h0, h1, 0x7632);
    const __half2 sum = __hadd2(*(const __half2*) &lo, *(const __half2*) &hi);
    const __half2 scale = __halves2half2(__ushort_as_half(0x6c00u), __ushort_as_half(0x6c00u));
    const __half2 w = __hmul2(sum, scale);
    return *(const uint32_t*) &w;
}

__device__ __forceinline__ void mma16816_f16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void fold_f16_block(float (&rh0)[4], float (&rh1)[4], const uint32_t (&dh0)[2],
                                               const uint32_t (&dh1)[2], float s0, float s1) {
    const float2 p0a = __half22float2(*reinterpret_cast<const __half2*>(&dh0[0]));
    const float2 p0b = __half22float2(*reinterpret_cast<const __half2*>(&dh0[1]));
    const float2 p1a = __half22float2(*reinterpret_cast<const __half2*>(&dh1[0]));
    const float2 p1b = __half22float2(*reinterpret_cast<const __half2*>(&dh1[1]));
    rh0[0] = fmaf(p0a.x, s0, rh0[0]);
    rh0[1] = fmaf(p0a.y, s1, rh0[1]);
    rh0[2] = fmaf(p0b.x, s0, rh0[2]);
    rh0[3] = fmaf(p0b.y, s1, rh0[3]);
    rh1[0] = fmaf(p1a.x, s0, rh1[0]);
    rh1[1] = fmaf(p1a.y, s1, rh1[1]);
    rh1[2] = fmaf(p1b.x, s0, rh1[2]);
    rh1[3] = fmaf(p1b.y, s1, rh1[3]);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template<int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

// Unified branch-free 3-word PAIR1 bit-window extractor covering all 36 PAIR1 formats (W16 n = 16..64 and
// W18 n = 44..64): since eb - ea <= 16 < 32, hi1 - hi0 is always 0 or 1 so at most 3 distinct 32-bit words are read.
struct DynPairWin3 {
    int idx[3];
    int sh[2];
    uint32_t d[2];
    bool same;
    __device__ __forceinline__ DynPairWin3(int lane, int n) {
        const int tw = n >> 1;
        const int e0 = ((8 * lane) * n) >> 4;
        const int e1 = (2 * n) >> 4;
        const int e3 = (4 * n) >> 4;
        const int e5 = (6 * n) >> 4;
        const int e7 = (8 * n) >> 4;
        const int ea = e0 + e3;
        const int eb = e0 + e7;
        const int hi0 = (ea - 1) >> 5;
        const int hi1 = (eb - 1) >> 5;
        idx[0] = hi0;
        idx[1] = (hi0 == 0) ? (tw - 1) : (hi0 - 1);
        idx[2] = hi1;
        sh[0] = ((hi0 + 1) << 5) - ea;
        sh[1] = ((hi1 + 1) << 5) - eb;
        d[0] = (uint32_t) (e3 - e1);
        d[1] = (uint32_t) (e7 - e5);
        same = (hi1 == hi0);
    }
    __device__ __forceinline__ void frag(const uint32_t* tile, uint32_t mult, uint32_t mask0, uint32_t mask1_rot3,
                                         uint32_t cw_mask, uint32_t (&a)[4]) const {
        const uint32_t w0 = tile[idx[0]];
        const uint32_t w1 = tile[idx[1]];
        const uint32_t w2 = tile[idx[2]];
        const uint32_t v0 = __funnelshift_r(w0, w1, sh[0]);
        const uint32_t v1 = __funnelshift_r(w2, same ? w1 : w0, sh[1]);
        a[0] = pair_bits_rot3((v0 >> d[0]) & cw_mask, mult, mask0, mask1_rot3);
        a[1] = pair_bits_rot3((v1 >> d[1]) & cw_mask, mult, mask0, mask1_rot3);
        a[2] = pair_bits_rot3(v0 & cw_mask, mult, mask0, mask1_rot3);
        a[3] = pair_bits_rot3(v1 & cw_mask, mult, mask0, mask1_rot3);
    }
};

// Warp-only 128-point FWHT: each of the 32 lanes holds 4 consecutive elements [4*lane .. 4*lane+3].
// Executes the exact same butterfly order as a 128-thread FWHT with zero __syncthreads() and zero shared memory.
__device__ __forceinline__ void fwht128_4(float (&v)[4], int lane) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], mask);
            v[j] = hi ? (o - v[j]) : (v[j] + o);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= 0.08838834764831845f;
}

__device__ __forceinline__ float warp_max_abs4(const float (&v)[4]) {
    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    return mx;
}

__device__ __forceinline__ int frag_pos16(int r) {
    const int t = (r & 7) >> 1;
    const int j = (r & 1) + ((r >> 3) << 1);
    return 4 * t + j;
}

// ---- Stage 0: write batch descriptors and tile work items on the compute stream (no H2D copy queue stall) ---------

__device__ __forceinline__ void write_batch_stage(int lane, const BatchParam& p, Expert* __restrict__ descs,
                                                  TileWork* __restrict__ work) {
    const bool active = lane < p.n;
    const int cnt = active ? p.n_rows[lane] : 0;
    const int nt = (cnt + p.t_tile - 1) / p.t_tile;
    int t_off = nt;
    int r_off = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int vt = __shfl_up_sync(0xffffffffu, t_off, o);
        const int vr = __shfl_up_sync(0xffffffffu, r_off, o);
        if (lane >= o) {
            t_off += vt;
            r_off += vr;
        }
    }
    if (active) {
        descs[lane] = p.ex[lane];
        const int t_base = t_off - nt;
        const int r_base = r_off - cnt;
        const int abs_r0 = p.row0[lane];
        for (int t = 0; t < nt; ++t) {
            const int off = t * p.t_tile;
            work[t_base + t] = TileWork{lane, abs_r0 + off, r_base + off, min(p.t_tile, cnt - off)};
        }
    }
    bk::pdl_launch_dependents();
}

__global__ void __launch_bounds__(32) stq_moe_write_batch_kernel(BatchParam p, Expert* descs, TileWork* work) {
    write_batch_stage((int) threadIdx.x, p, descs, work);
}

// ---- Stage 1: dual gate+up input Hadamard-128 (4 warps = 4 tokens in parallel, 1 barrier) + coalesced STG.128 -----

template<int T_TILE, bool X_F16>
__device__ __forceinline__ void in_stage(unsigned bx, unsigned by, unsigned bz, unsigned tx,
                                         __half (*sm_hi)[8][4][16], const Expert* __restrict__ descs,
                                         const TileWork* __restrict__ work, const int32_t* __restrict__ src_ids,
                                         const float* __restrict__ x, const uint16_t* __restrict__ x_f16,
                                         __half* __restrict__ hi, float* __restrict__ inv, int n_embd, int n_ff) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int tid = (int) by;
    const TileWork tw = work[tid];
    const int lt0 = (int) bz * 4;
    if (lt0 >= tw.n_tok) return;
    const int cnt = min(4, tw.n_tok - lt0);

    const int blk = (int) bx;
    const int warp = (int) (tx >> 5), lane = (int) (tx & 31u);
    if (warp < cnt) {
        const int i0 = blk * kHad + 4 * lane;
        const int kt_loc_w = lane >> 2;
        const int q = lane & 3;
        const int fp0 = frag_pos16(4 * q);
        const int fp2 = frag_pos16(4 * q + 2);
        const size_t nb = (size_t) (n_embd / kHad);

        const Expert& d = descs[tw.ex];
        const __half2* vec2 = (const __half2*) (d.blob + d.vec_off);
        const float2 sg0 = __half22float2(vec2[(i0) >> 1]);
        const float2 sg1 = __half22float2(vec2[(i0 + 2) >> 1]);
        const float2 su0 = __half22float2(vec2[(n_embd + n_ff + i0) >> 1]);
        const float2 su1 = __half22float2(vec2[(n_embd + n_ff + i0 + 2) >> 1]);

        const int tok = src_ids[tw.row0 + lt0 + warp];
        float4 xv;
        if constexpr (X_F16) {
            const uint2 h4 = *reinterpret_cast<const uint2*>(x_f16 + (size_t) tok * (size_t) n_embd + (size_t) i0);
            const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
            const float2 hi2 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
            xv = make_float4(lo.x, lo.y, hi2.x, hi2.y);
        } else {
            xv = *reinterpret_cast<const float4*>(x + (size_t) tok * (size_t) n_embd + (size_t) i0);
        }

        float vg[4] = {xv.x * sg0.x, xv.y * sg0.y, xv.z * sg1.x, xv.w * sg1.y};
        float vu[4] = {xv.x * su0.x, xv.y * su0.y, xv.z * su1.x, xv.w * su1.y};
        fwht128_4(vg, lane);
        fwht128_4(vu, lane);

        auto scale_store = [&](const float (&v)[4], int m) {
            const float amax = warp_max_abs4(v);
            const bool live = amax >= 0x1p-100f;
            const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
            // Scale amax to <= 2^6 = 64 so a 128-element partial dot product with PAIR1 weights (|w| <= 4) stays
            // strictly below FP16 max (32768 < 65504) for overflow-free FP16-accumulate MMA.
            const float s = live ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
            *reinterpret_cast<__half2*>(&sm_hi[m][kt_loc_w][warp][fp0]) = __float22half2_rn(make_float2(v[0] * s, v[1] * s));
            *reinterpret_cast<__half2*>(&sm_hi[m][kt_loc_w][warp][fp2]) = __float22half2_rn(make_float2(v[2] * s, v[3] * s));
            if (lane == 0) {
                const size_t tm = (size_t) tid * 2u + (size_t) m;
                inv[(tm * nb + (size_t) blk) * (size_t) T_TILE + (size_t) (lt0 + warp)] =
                    live ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
            }
        };
        scale_store(vg, 0);
        scale_store(vu, 1);
    }
    __syncthreads();

    const int m = (int) (tx >> 6);
    const int slot = (int) (tx & 63u);
    const int kt_loc = slot >> 3;
    const int k_tok = (slot >> 1) & 3;
    const int u4_half = slot & 1;
    if (k_tok < cnt) {
        const size_t kt_n = (size_t) (n_embd >> 4);
        const size_t kt = (size_t) blk * 8u + (size_t) kt_loc;
        const size_t tm = (size_t) tid * 2u + (size_t) m;
        uint4* dst4 = (uint4*) (hi + ((tm * kt_n + kt) * (size_t) T_TILE + (size_t) (lt0 + k_tok)) * 16u);
        const uint4* src4 = (const uint4*) sm_hi[m][kt_loc][k_tok];
        dst4[u4_half] = src4[u4_half];
    }
}

template<int T_TILE, bool X_F16>
__global__ void __launch_bounds__(kHad) stq_moe_in_kernel(const Expert* descs, const TileWork* work,
                                                          const int32_t* src_ids, const float* x,
                                                          const uint16_t* x_f16, __half* hi, float* inv, int n_embd,
                                                          int n_ff) {
    alignas(16) __shared__ __half sm_hi[2][8][4][16];
    in_stage<T_TILE, X_F16>(blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, sm_hi, descs, work, src_ids, x, x_f16, hi,
                            inv, n_embd, n_ff);
}

// ---- Stage 2: 4-warp band-pair WS8 / WS16 / WS32 / WS64 (0 bar.sync inside K-loop) --------------------------------

template<int T_TILE>
union Ws4Smem {
    static constexpr int kPartTok = (T_TILE > 32) ? 32 : T_TILE;
    uint32_t wsmem[kKWarps][2][256];       // 8 KiB during K-loop
    float part[2][kKWarps][kPartTok][16];  // 4 / 8 / 16 KiB after K-loop (WS64 reduces in two 32-token halves)
};

template<int G_MAX, int T_TILE, bool IS_DOWN>
__device__ __forceinline__ void ws4_stage(unsigned bx, unsigned by, int warp, int lane, const Expert* __restrict__ descs,
                                          const TileWork* __restrict__ work, const __half* __restrict__ hi,
                                          const float* __restrict__ inv, float* __restrict__ out, int K, int rows,
                                          int cap_rows, Ws4Smem<T_TILE>& sm) {
    bk::pdl_wait();
    const int tid = (int) by;
    const TileWork tw = work[tid];
    const Expert& d = descs[tw.ex];
    const int pbands = rows / 32;
    const int m = IS_DOWN ? 0 : ((int) bx / pbands);
    const int pb = IS_DOWN ? (int) bx : ((int) bx % pbands);
    const int n = IS_DOWN ? (int) d.d_n : (m ? (int) d.u_n : (int) d.g_n);
    const int W = n >> 1;
    const uint32_t mult = IS_DOWN ? d.d_mult : (m ? d.u_mult : d.g_mult);
    const uint32_t mask0 = IS_DOWN ? d.d_mask0 : (m ? d.u_mask0 : d.g_mask0);
    const uint32_t mask1 = IS_DOWN ? d.d_mask1 : (m ? d.u_mask1 : d.g_mask1);
    const uint32_t cw_mask = IS_DOWN ? d.d_cw_mask : (m ? d.u_cw_mask : d.g_cw_mask);

    const int kt_n = K / 16;
    const int nb = K / kHad;
    const int b0 = warp * nb / kKWarps;
    const int b1 = (warp + 1) * nb / kKWarps;
    const size_t mat_off = IS_DOWN ? (size_t) d.down_off : (m ? (size_t) d.up_off : 0u);
    const uint32_t* pair_tiles = (const uint32_t*) (d.blob + mat_off) + (size_t) pb * (size_t) kt_n * (size_t) n;

    auto issue_half = [&](int stage, int hidx) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        uint4* dst4 = (uint4*) sm.wsmem[warp][stage];
        if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane);
        if (n > 32 && lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
        cp_async_commit();
    };
    if (b0 < b1) issue_half(0, 2 * b0);

    const int gid = lane >> 2;
    const int tig = lane & 3;
    constexpr int kNMat = IS_DOWN ? 1 : 2;
    const size_t tm = (size_t) tid * (size_t) kNMat + (size_t) m;
    const int kt_stride = T_TILE * 4;
    const uint2* __restrict__ hi_m = (const uint2*) hi + tm * (size_t) kt_n * (size_t) kt_stride + tig;
    const float* __restrict__ inv_m = inv + tm * (size_t) nb * (size_t) T_TILE;

    int t_off[G_MAX];
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) t_off[g] = 4 * min(8 * g + gid, tw.n_tok - 1);

    float rh0[G_MAX][4] = {};
    float rh1[G_MAX][4] = {};

    if (b0 < b1) {
        const DynPairWin3 lw(lane, n);
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            uint32_t dh0[G_MAX][2] = {};
            uint32_t dh1[G_MAX][2] = {};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = sm.wsmem[warp][stage];
                const uint2* xh_i = hi_m + (size_t) (8 * b + 4 * half) * (size_t) kt_stride;
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    uint2 hv[G_MAX];
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) hv[g] = __ldg(xh_i + t_off[g]);
                    xh_i += kt_stride;
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t af[4];
                    lw.frag(t0, mult, mask0, mask1, cw_mask, af);
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) mma16816_f16(dh0[g], af, hv[g].x, hv[g].y);
                    lw.frag(t1, mult, mask0, mask1, cw_mask, af);
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) mma16816_f16(dh1[g], af, hv[g].x, hv[g].y);
                }
                __syncwarp();
                stage ^= 1;
            }
            const float* inv_b = inv_m + (size_t) b * (size_t) T_TILE;
#pragma unroll
            for (int g = 0; g < G_MAX; ++g) {
                const int c0 = min(8 * g + 2 * tig, tw.n_tok - 1);
                const int c1 = min(8 * g + 2 * tig + 1, tw.n_tok - 1);
                fold_f16_block(rh0[g], rh1[g], dh0[g], dh1[g], __ldg(inv_b + c0), __ldg(inv_b + c1));
            }
        }
    }

    // Signal dependents only after the K-loop so waiting blocks do not occupy SM slots during the compute loop.
    bk::pdl_launch_dependents();
    float* om = out + (size_t) m * (size_t) cap_rows * (size_t) rows;
    constexpr int kPartG = (G_MAX > 4) ? 4 : G_MAX;
    constexpr int kPartTok = kPartG * 8;
#pragma unroll
    for (int g_base = 0; g_base < G_MAX; g_base += kPartG) {
        const int tok_base = g_base * 8;
        if (tok_base >= tw.n_tok) break;
        __syncthreads();
#pragma unroll
        for (int g_loc = 0; g_loc < kPartG; ++g_loc) {
            const int g = g_base + g_loc;
            const int lc0 = 8 * g_loc + 2 * tig, lc1 = lc0 + 1;
            if (tok_base + lc0 < tw.n_tok) {
                sm.part[0][warp][lc0][gid] = rh0[g][0];
                sm.part[0][warp][lc0][gid + 8] = rh0[g][2];
                sm.part[1][warp][lc0][gid] = rh1[g][0];
                sm.part[1][warp][lc0][gid + 8] = rh1[g][2];
            }
            if (tok_base + lc1 < tw.n_tok) {
                sm.part[0][warp][lc1][gid] = rh0[g][1];
                sm.part[0][warp][lc1][gid + 8] = rh0[g][3];
                sm.part[1][warp][lc1][gid] = rh1[g][1];
                sm.part[1][warp][lc1][gid + 8] = rh1[g][3];
            }
        }
        __syncthreads();
        const int n_part = min(kPartTok, tw.n_tok - tok_base);
        for (int idx = (int) threadIdx.x; idx < 32 * n_part; idx += 32 * kKWarps) {
            const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
            float v = sm.part[s2][0][c][o16];
#pragma unroll
            for (int w = 1; w < kKWarps; ++w) v += sm.part[s2][w][c][o16];
            om[(size_t) (tw.local_row0 + tok_base + c) * (size_t) rows + (size_t) (32 * pb + o)] = v;
        }
    }
}

template<bool IS_DOWN>
__global__ void __launch_bounds__(32 * kKWarps, 6)
stq_moe_ws8_kernel(const Expert* descs, const TileWork* work, const __half* hi, const float* inv, float* out, int K,
                   int rows, int cap_rows) {
    alignas(16) __shared__ Ws4Smem<8> sm;
    ws4_stage<1, 8, IS_DOWN>(blockIdx.x, blockIdx.y, (int) (threadIdx.x >> 5), (int) (threadIdx.x & 31u), descs, work,
                             hi, inv, out, K, rows, cap_rows, sm);
}

template<bool IS_DOWN>
__global__ void __launch_bounds__(32 * kKWarps, 6)
stq_moe_ws16_kernel(const Expert* descs, const TileWork* work, const __half* hi, const float* inv, float* out, int K,
                    int rows, int cap_rows) {
    alignas(16) __shared__ Ws4Smem<16> sm;
    ws4_stage<2, 16, IS_DOWN>(blockIdx.x, blockIdx.y, (int) (threadIdx.x >> 5), (int) (threadIdx.x & 31u), descs, work,
                              hi, inv, out, K, rows, cap_rows, sm);
}

template<bool IS_DOWN>
__global__ void __launch_bounds__(32 * kKWarps, 4)
stq_moe_ws32_kernel(const Expert* descs, const TileWork* work, const __half* hi, const float* inv, float* out, int K,
                    int rows, int cap_rows) {
    alignas(16) __shared__ Ws4Smem<32> sm;
    ws4_stage<4, 32, IS_DOWN>(blockIdx.x, blockIdx.y, (int) (threadIdx.x >> 5), (int) (threadIdx.x & 31u), descs, work,
                              hi, inv, out, K, rows, cap_rows, sm);
}

template<bool IS_DOWN>
__global__ void __launch_bounds__(32 * kKWarps, 3)
stq_moe_ws64_kernel(const Expert* descs, const TileWork* work, const __half* hi, const float* inv, float* out, int K,
                    int rows, int cap_rows) {
    alignas(16) __shared__ Ws4Smem<64> sm;
    ws4_stage<8, 64, IS_DOWN>(blockIdx.x, blockIdx.y, (int) (threadIdx.x >> 5), (int) (threadIdx.x & 31u), descs, work,
                              hi, inv, out, K, rows, cap_rows, sm);
}

// ---- Stage 3: fused output Hadamard + SwiGLU + down input Hadamard/scale (4 warps = 4 tokens, 1 barrier) ---------

template<int T_TILE>
__device__ __forceinline__ void swiglu_in_stage(unsigned bx, unsigned by, unsigned bz, unsigned tx,
                                                __half (*sm_hi)[4][16], const Expert* __restrict__ descs,
                                                const TileWork* __restrict__ work, const float* __restrict__ u_gu,
                                                __half* __restrict__ hi_d, float* __restrict__ inv_d,
                                                float* __restrict__ h_out, int n_embd, int n_ff, int cap_rows,
                                                float swiglu_limit, float gate_softcap, float up_softcap) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int tid = (int) by;
    const TileWork tw = work[tid];
    const int lt0 = (int) bz * 4;
    if (lt0 >= tw.n_tok) return;
    const int cnt = min(4, tw.n_tok - lt0);

    const int blk = (int) bx;
    const int warp = (int) (tx >> 5), lane = (int) (tx & 31u);
    if (warp < cnt) {
        const int i0 = blk * kHad + 4 * lane;
        const int kt_loc_w = lane >> 2;
        const int q = lane & 3;
        const int fp0 = frag_pos16(4 * q);
        const int fp2 = frag_pos16(4 * q + 2);
        const size_t nb = (size_t) (n_ff / kHad);

        const Expert& d = descs[tw.ex];
        const __half2* vec2 = (const __half2*) (d.blob + d.vec_off);
        const float2 svg0 = __half22float2(vec2[(n_embd + i0) >> 1]);
        const float2 svg1 = __half22float2(vec2[(n_embd + i0 + 2) >> 1]);
        const float2 svu0 = __half22float2(vec2[(2 * n_embd + n_ff + i0) >> 1]);
        const float2 svu1 = __half22float2(vec2[(2 * n_embd + n_ff + i0 + 2) >> 1]);
        const float2 sud0 = __half22float2(vec2[(2 * (n_embd + n_ff) + i0) >> 1]);
        const float2 sud1 = __half22float2(vec2[(2 * (n_embd + n_ff) + i0 + 2) >> 1]);
        const float svg[4] = {svg0.x, svg0.y, svg1.x, svg1.y};
        const float svu[4] = {svu0.x, svu0.y, svu1.x, svu1.y};
        const float sud[4] = {sud0.x, sud0.y, sud1.x, sud1.y};

        const int lr = tw.local_row0 + lt0 + warp;
        const float4 ug4 = *reinterpret_cast<const float4*>(u_gu + (size_t) lr * (size_t) n_ff + (size_t) i0);
        const float4 uu4 =
            *reinterpret_cast<const float4*>(u_gu + (size_t) (cap_rows + lr) * (size_t) n_ff + (size_t) i0);
        float gv[4] = {ug4.x, ug4.y, ug4.z, ug4.w};
        float uv[4] = {uu4.x, uu4.y, uu4.z, uu4.w};
        fwht128_4(gv, lane);
        fwht128_4(uv, lane);

        float hv[4];
        float dv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g = gv[j] * svg[j];
            float u = uv[j] * svu[j];
            if (gate_softcap > 0.0f) {
                const float sg = __fmul_rn(gate_softcap * tanhf(g / gate_softcap), 1.0f / (1.0f + expf(-g)));
                const float su = up_softcap > 0.0f ? (up_softcap * tanhf(u / up_softcap)) : u;
                hv[j] = __fmul_rn(sg, su);
            } else {
                if (swiglu_limit > 0.0f) {
                    g = fminf(g, swiglu_limit);
                    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                }
                hv[j] = (g / (1.0f + expf(-g))) * u;
            }
            dv[j] = hv[j] * sud[j];
        }
        if (h_out) {
            *reinterpret_cast<float4*>(h_out + (size_t) (tw.row0 + lt0 + warp) * (size_t) n_ff + (size_t) i0) =
                make_float4(hv[0], hv[1], hv[2], hv[3]);
        }
        fwht128_4(dv, lane);

        const float amax = warp_max_abs4(dv);
        const bool live = amax >= 0x1p-100f;
        const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
        const float s = live ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
        *reinterpret_cast<__half2*>(&sm_hi[kt_loc_w][warp][fp0]) = __float22half2_rn(make_float2(dv[0] * s, dv[1] * s));
        *reinterpret_cast<__half2*>(&sm_hi[kt_loc_w][warp][fp2]) = __float22half2_rn(make_float2(dv[2] * s, dv[3] * s));
        if (lane == 0) {
            inv_d[((size_t) tid * nb + (size_t) blk) * (size_t) T_TILE + (size_t) (lt0 + warp)] =
                live ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
        }
    }
    __syncthreads();

    if (tx < 64u) {
        const int slot = (int) tx;
        const int kt_loc = slot >> 3;
        const int k_tok = (slot >> 1) & 3;
        const int u4_half = slot & 1;
        if (k_tok < cnt) {
            const size_t kt_n = (size_t) (n_ff >> 4);
            const size_t kt = (size_t) blk * 8u + (size_t) kt_loc;
            uint4* dst4 = (uint4*) (hi_d + (((size_t) tid * kt_n + kt) * (size_t) T_TILE + (size_t) (lt0 + k_tok)) * 16u);
            const uint4* src4 = (const uint4*) sm_hi[kt_loc][k_tok];
            dst4[u4_half] = src4[u4_half];
        }
    }
}

template<int T_TILE>
__global__ void __launch_bounds__(kHad)
stq_moe_swiglu_in_kernel(const Expert* descs, const TileWork* work, const float* u_gu, __half* hi_d, float* inv_d,
                         float* h_out, int n_embd, int n_ff, int cap_rows, float swiglu_limit, float gate_softcap,
                         float up_softcap) {
    alignas(16) __shared__ __half sm_hi[8][4][16];
    swiglu_in_stage<T_TILE>(blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, sm_hi, descs, work, u_gu, hi_d, inv_d,
                            h_out, n_embd, n_ff, cap_rows, swiglu_limit, gate_softcap, up_softcap);
}

// ---- Stage 4: 4-token down output Hadamard-128 * svh_d -> Dm (4 warps = 4 tokens, 0 barriers, 0 SMEM) -------------

__device__ __forceinline__ void out_stage(unsigned bx, unsigned by, unsigned bz, unsigned tx,
                                          const Expert* __restrict__ descs, const TileWork* __restrict__ work,
                                          const float* __restrict__ u_d, float* __restrict__ dm, int n_embd, int n_ff) {
    bk::pdl_wait();
    const int tid = (int) by;
    const TileWork tw = work[tid];
    const int lt0 = (int) bz * 4;
    const int warp = (int) (tx >> 5), lane = (int) (tx & 31u);
    if (lt0 + warp >= tw.n_tok) return;
    const int i0 = (int) bx * kHad + 4 * lane;
    const Expert& d = descs[tw.ex];
    const __half2* svh2 = (const __half2*) ((const __half*) (d.blob + d.vec_off) + 2 * (n_embd + n_ff) + n_ff);
    const float2 sv0 = __half22float2(svh2[i0 >> 1]);
    const float2 sv1 = __half22float2(svh2[(i0 + 2) >> 1]);
    const int lr = tw.local_row0 + lt0 + warp;
    const float4 u4 = *reinterpret_cast<const float4*>(u_d + (size_t) lr * (size_t) n_embd + (size_t) i0);
    float v[4] = {u4.x, u4.y, u4.z, u4.w};
    fwht128_4(v, lane);
    *reinterpret_cast<float4*>(dm + (size_t) (tw.row0 + lt0 + warp) * (size_t) n_embd + (size_t) i0) =
        make_float4(v[0] * sv0.x, v[1] * sv0.y, v[2] * sv1.x, v[3] * sv1.y);
}

__global__ void __launch_bounds__(kHad) stq_moe_out_kernel(const Expert* descs, const TileWork* work, const float* u_d,
                                                           float* dm, int n_embd, int n_ff) {
    out_stage(blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, descs, work, u_d, dm, n_embd, n_ff);
}

template<class Kernel, class... Args>
void launch_ws_grid(Kernel kernel, dim3 grd, dim3 blk, int blk_per_sm, cudaStream_t st, Args... args) {
    const unsigned wave = (unsigned) current_device_sm_count() * (unsigned) blk_per_sm;
    if (grd.x * grd.y < wave) {
        (void) bk::pdl_consume_plain();
        kernel<<<grd, blk, 0, st>>>(args...);
    } else {
        bk::launch_pdl(kernel, grd, blk, 0, st, args...);
    }
}

template<int T_TILE>
void launch_pipeline(const BatchParam& bp, int total_tiles, const ScratchView& sc, const RunArgs& a, cudaStream_t st) {
    constexpr int kBlkPerSm = (T_TILE == 64) ? 3 : ((T_TILE == 32) ? 4 : 6);
    const int n_embd = (int) a.n_embd;
    const int n_ff = (int) a.n_ff;
    const int cap_rows = (int) a.cap_rows;
    const unsigned tz = (unsigned) (T_TILE / 4);
    const dim3 grd_in((unsigned) (n_embd / kHad), (unsigned) total_tiles, tz);
    const dim3 grd_gu((unsigned) (2 * (n_ff / 32)), (unsigned) total_tiles);
    const dim3 grd_sw((unsigned) (n_ff / kHad), (unsigned) total_tiles, tz);
    const dim3 grd_dn((unsigned) (n_embd / 32), (unsigned) total_tiles);
    const dim3 grd_out((unsigned) (n_embd / kHad), (unsigned) total_tiles, tz);
    const dim3 blk_ws(32 * kKWarps);

    stq_moe_write_batch_kernel<<<1, 32, 0, st>>>(bp, sc.descs, sc.work);
    ck("write_batch");

    bk::PdlScope pdl(true, /*first_plain=*/false);
    if (a.x != nullptr) {
        bk::launch_pdl(stq_moe_in_kernel<T_TILE, false>, grd_in, dim3(kHad), 0, st, sc.descs, sc.work, a.src_ids, a.x,
                       nullptr, sc.hi, sc.inv, n_embd, n_ff);
    } else {
        bk::launch_pdl(stq_moe_in_kernel<T_TILE, true>, grd_in, dim3(kHad), 0, st, sc.descs, sc.work, a.src_ids,
                       nullptr, a.x_f16, sc.hi, sc.inv, n_embd, n_ff);
    }
    ck("in");

    if constexpr (T_TILE == 8) {
        launch_ws_grid(stq_moe_ws8_kernel<false>, grd_gu, blk_ws, kBlkPerSm, st, sc.descs, sc.work, sc.hi, sc.inv,
                       sc.u, n_embd, n_ff, cap_rows);
    } else if constexpr (T_TILE == 16) {
        launch_ws_grid(stq_moe_ws16_kernel<false>, grd_gu, blk_ws, kBlkPerSm, st, sc.descs, sc.work, sc.hi, sc.inv,
                       sc.u, n_embd, n_ff, cap_rows);
    } else if constexpr (T_TILE == 32) {
        launch_ws_grid(stq_moe_ws32_kernel<false>, grd_gu, blk_ws, kBlkPerSm, st, sc.descs, sc.work, sc.hi, sc.inv,
                       sc.u, n_embd, n_ff, cap_rows);
    } else {
        launch_ws_grid(stq_moe_ws64_kernel<false>, grd_gu, blk_ws, kBlkPerSm, st, sc.descs, sc.work, sc.hi, sc.inv,
                       sc.u, n_embd, n_ff, cap_rows);
    }
    ck("gu");

    bk::launch_pdl(stq_moe_swiglu_in_kernel<T_TILE>, grd_sw, dim3(kHad), 0, st, sc.descs, sc.work, sc.u, sc.hi, sc.inv,
                   a.h_out, n_embd, n_ff, cap_rows, a.swiglu_limit, a.gate_softcap, a.up_softcap);
    ck("swiglu_in");

    if constexpr (T_TILE == 8) {
        launch_ws_grid(stq_moe_ws8_kernel<true>, grd_dn, blk_ws, kBlkPerSm, st, sc.descs, sc.work, sc.hi, sc.inv, sc.u,
                       n_ff, n_embd, cap_rows);
    } else if constexpr (T_TILE == 16) {
        launch_ws_grid(stq_moe_ws16_kernel<true>, grd_dn, blk_ws, kBlkPerSm, st, sc.descs, sc.work, sc.hi, sc.inv, sc.u,
                       n_ff, n_embd, cap_rows);
    } else if constexpr (T_TILE == 32) {
        launch_ws_grid(stq_moe_ws32_kernel<true>, grd_dn, blk_ws, kBlkPerSm, st, sc.descs, sc.work, sc.hi, sc.inv, sc.u,
                       n_ff, n_embd, cap_rows);
    } else {
        launch_ws_grid(stq_moe_ws64_kernel<true>, grd_dn, blk_ws, kBlkPerSm, st, sc.descs, sc.work, sc.hi, sc.inv, sc.u,
                       n_ff, n_embd, cap_rows);
    }
    ck("down");

    bk::launch_pdl(stq_moe_out_kernel, grd_out, dim3(kHad), 0, st, sc.descs, sc.work, sc.u, a.dm, n_embd, n_ff);
    ck("out");
}

}  // namespace

Expert make_expert(int g_type, int u_type, int d_type, int64_t n_embd, int64_t n_ff, const uint8_t* blob) {
    namespace cpu = basalt::kernels::cpu;
    if (!cpu::stq_pair_supported(g_type) || !cpu::stq_pair_supported(u_type) || !cpu::stq_pair_supported(d_type)) {
        basalt::log::error("basalt", "prefill stq: unsupported PAIR1 types (%d, %d, %d)", g_type, u_type, d_type);
        std::exit(1);
    }
    const int gn = cpu::stq_pair_n(g_type);
    const int un = cpu::stq_pair_n(u_type);
    const int dn = cpu::stq_pair_n(d_type);
    const auto& gp = cpu::stq_pair_row(gn);
    const auto& up = cpu::stq_pair_row(un);
    const auto& dp = cpu::stq_pair_row(dn);
    const auto rot3 = [](const cpu::StqPair& p) -> uint32_t {
        return p.rot == 19 ? ((p.mask1 >> 16) | (p.mask1 << 16)) : p.mask1;
    };
    const auto cw_mask = [](int ty) -> uint32_t {
        return cpu::stq_pair_window(ty) == cpu::kStqPairW18Window ? 0x3FFFFu : 0xFFFFu;
    };
    const size_t g_bytes = cpu::stq_pair_matrix_bytes(g_type, n_embd, n_ff);
    const size_t u_bytes = cpu::stq_pair_matrix_bytes(u_type, n_embd, n_ff);
    const size_t d_bytes = cpu::stq_pair_matrix_bytes(d_type, n_ff, n_embd);

    Expert e{};
    e.blob = blob;
    e.up_off = (uint32_t) g_bytes;
    e.down_off = (uint32_t) (g_bytes + u_bytes);
    e.vec_off = (uint32_t) (g_bytes + u_bytes + d_bytes);
    e.g_n = (uint16_t) gn;
    e.u_n = (uint16_t) un;
    e.d_n = (uint16_t) dn;
    e.g_mult = gp.mult;
    e.g_mask0 = gp.mask0;
    e.g_mask1 = rot3(gp);
    e.g_cw_mask = cw_mask(g_type);
    e.u_mult = up.mult;
    e.u_mask0 = up.mask0;
    e.u_mask1 = rot3(up);
    e.u_cw_mask = cw_mask(u_type);
    e.d_mult = dp.mult;
    e.d_mask0 = dp.mask0;
    e.d_mask1 = rot3(dp);
    e.d_cw_mask = cw_mask(d_type);
    return e;
}

size_t scratch_bytes(int64_t cap_rows, int max_group, int64_t n_embd, int64_t n_ff) noexcept {
    size_t bytes = 0;
    (void) carve_scratch(nullptr, std::max<int64_t>(cap_rows, 1), std::max(max_group, 1), n_embd, n_ff, &bytes);
    return bytes;
}

void run(const Batch& b, const RunArgs& a, void* stream) {
    if (b.n <= 0) return;
    if (b.n > kMaxGroup || b.n > a.max_group) {
        basalt::log::error("basalt", "prefill stq: batch size %d exceeds limit %d", b.n,
                           std::min(kMaxGroup, a.max_group));
        std::exit(1);
    }
    if (a.x == nullptr && a.x_f16 == nullptr) {
        basalt::log::error("basalt", "prefill stq: missing input activation pointer (x and x_f16 both null)");
        std::exit(1);
    }
    if (a.n_embd <= 0 || a.n_ff <= 0 || a.n_embd % kHad != 0 || a.n_ff % kHad != 0) {
        basalt::log::error("basalt", "prefill stq: geometry %lld x %lld not divisible by 128", (long long) a.n_embd,
                           (long long) a.n_ff);
        std::exit(1);
    }
    int64_t total_rows = 0;
    int active_ex = 0;
    for (int i = 0; i < b.n; ++i) {
        if (b.n_rows[i] < 0) {
            basalt::log::error("basalt", "prefill stq: negative row count %d at slot %d", b.n_rows[i], i);
            std::exit(1);
        }
        if (b.n_rows[i] > 0) {
            total_rows += b.n_rows[i];
            ++active_ex;
        }
    }
    if (total_rows == 0) return;
    if (total_rows > a.cap_rows) {
        basalt::log::error("basalt", "prefill stq: batch rows %lld exceed scratch cap %lld", (long long) total_rows,
                           (long long) a.cap_rows);
        std::exit(1);
    }

    int t_tile = 64;
    if (total_rows <= (int64_t) active_ex * 8) t_tile = 8;
    else if (total_rows <= (int64_t) active_ex * 20) t_tile = 16;
    else if (total_rows <= (int64_t) active_ex * 40) t_tile = 32;

    BatchParam bp{};
    bp.n = b.n;
    bp.t_tile = t_tile;
    int total_tiles = 0;
    for (int i = 0; i < b.n; ++i) {
        bp.ex[i] = b.ex[i];
        bp.row0[i] = b.row0[i];
        bp.n_rows[i] = b.n_rows[i];
        if (b.n_rows[i] > 0) total_tiles += (b.n_rows[i] + t_tile - 1) / t_tile;
    }
    if (total_tiles > 65535) {
        basalt::log::error("basalt", "prefill stq: tile grid %d exceeds CUDA gridDim.y limit", total_tiles);
        std::exit(1);
    }

    const ScratchView sc = carve_scratch(a.scratch, a.cap_rows, a.max_group, a.n_embd, a.n_ff, nullptr);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (t_tile == 8) launch_pipeline<8>(bp, total_tiles, sc, a, st);
    else if (t_tile == 16) launch_pipeline<16>(bp, total_tiles, sc, a, st);
    else if (t_tile == 32) launch_pipeline<32>(bp, total_tiles, sc, a, st);
    else launch_pipeline<64>(bp, total_tiles, sc, a, st);
}

}  // namespace basalt::prefill::stq
