// src/kernels/cuda/stq_dense_ws.cu - weight-stationary dense STQ-Trellis (PAIR1) decode kernels for
// T = 9..64: 32-row band-pair all-register kernels (ws16 for T = 9..16 at 4 blk/SM, ws32 for T = 17..32 at
// 4 blk/SM or, for wide outputs, over two bands that share their activation reads at 2 blk/SM, and an 8-warp ws64 for
// T = 33..64 that shares each weight tile between its two 32-token halves and splits the trellis decode across the
// pair, at 2 blk/SM). Every variant executes the exact same 4 K-block partition,
// mma.m16n8k16 order, FP16 block accumulation, FP32 fold order, and warp reduction order as stq_dense.cu (T = 1..8),
// guaranteeing 32-bit row identity across T = 1..64.
#include "stq_dense_internal.cuh"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels::stq_detail {
namespace {

namespace bk = basalt::kernels;

// The decode policies of stq_dense.cu's twin kernels here: both take a dual launch's per-matrix (m = 0: w0,
// m = 1: w1) parameters; the dynamic policy resolves the rate at run time, the static one has it at compile time.
template<int N, bool COMPACT = true>
struct StaticWsPolicy {
    using LW = StaticPairWin<N, COMPACT>;
    static constexpr bool kStatic = true;
    static constexpr int kN = N;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs&, int) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.cw_mask, af);
    }
};

template<int KIND>
struct DynWsPolicy {
    using LW = DynPairWin<KIND>;
    static constexpr bool kStatic = false;
    static constexpr int kN = 0;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs& a, int m) { return m == 0 ? a.n : a.n1; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.mult, pp.mask0, pp.mask1, pp.cw_mask, af);
    }
};

// Dense EXL3 mul1 codebook policy (KIND 1/2/3 by k2 = a.n / 8), no PAIR1 params.
template<int KIND>
struct Mul1WsPolicy {
    using LW = Mul1Win<KIND>;
    static constexpr bool kStatic = false;
    static constexpr int kN = 0;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n / 8); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs& a, int m) { return m == 0 ? a.n : a.n1; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams&,
                                                uint32_t (&af)[4]) {
        mul1_frag<KIND>(lw, w, lw.k2, af);
    }
};

// ---- WS16 (T = 9..16) / WS32 (T = 17..64 via grid.y = 1 or 2): unified 4-warp 32-row band-pair kernel ---------------
// Each warp owns one K-slice (b0..b1) and G_MAX * 8 tokens starting at tok0 = blockIdx.y * T_MAX, decoding every weight
// tile once with no cross-warp barriers inside the K-loop (ws16: 4 blk/SM, 12 KiB SMEM; ws32: 4 blk/SM, 16 KiB SMEM).

template<int T_MAX>
union Ws4Smem {
    uint32_t wsmem[kDecodeWarps][2][384];    // 12 KiB (live during the K-loop; mul1 n up to 96 words)
    float part[2][kDecodeWarps][T_MAX][16];  // 8 KiB (ws16) or 16 KiB (ws32), live after the K-loop
};

// AHEAD: the activations of a half K-block's four tiles are read into registers a half block before their products, so a
// warp does not wait on global memory at every tile.
template<int G_MAX, int T_MAX, bool AHEAD, class Policy>
__device__ __forceinline__ void ws4_stage(const DenseRowsArgs& a, unsigned bx, unsigned by, int warp, int lane,
                                          Ws4Smem<T_MAX>& sm) {
    using LW = typename Policy::LW;
    const int pbands = a.rows / 32, m = (int) bx / pbands, pb = (int) bx % pbands;
    const int tok0 = (G_MAX == 2) ? 0 : (int) by * T_MAX;
    const int n = Policy::rate_n(a, m);
    const int W = n >> 1;
    const LW lw = Policy::make(lane, n);
    const PairParams pp{(m == 0) ? a.mult : a.mult1, (m == 0) ? a.mask0 : a.mask0_1, (m == 0) ? a.mask1 : a.mask1_1,
                        (m == 0) ? a.cw_mask : a.cw_mask1};
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int b0 = warp * nb / kDecodeWarps, b1 = (warp + 1) * nb / kDecodeWarps;
    const uint32_t* pair_tiles = (m == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) kt_n * (size_t) n;

    const uint64_t pol = ptx::evict_first_policy();
    auto issue_half = [&](int stage, int hidx) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        uint4* dst4 = (uint4*) sm.wsmem[warp][stage];
        for (int c = lane; c < n; c += 32) cp_async_cg_16(dst4 + c, src4 + c, pol);
        cp_async_commit();
    };
    if (b0 < b1) issue_half(0, 2 * b0);
    bk::pdl_wait();

    const int gid = lane >> 2, tig = lane & 3;
    const int kt_stride = a.T * 4;
    const int xs = a.n_slots > 1 ? dense_slot_of(a, 32 * pb) : m;
    const uint2* __restrict__ hi_m = (const uint2*) a.hi + (size_t) xs * (size_t) kt_n * (size_t) kt_stride + tig;
    const float* __restrict__ inv_m = a.inv + (size_t) xs * (size_t) nb * (size_t) a.T;
    int t_off[G_MAX];
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) t_off[g] = 4 * min(tok0 + 8 * g + gid, a.T - 1);

    float rh0[G_MAX][4] = {};
    float rh1[G_MAX][4] = {};

    if (b0 < b1) {
        int stage = 0;
        uint2 hvb[AHEAD ? 2 : 1][AHEAD ? 4 : 1][G_MAX];
        const auto load_ahead = [&](uint2 (&v)[AHEAD ? 4 : 1][G_MAX], int hidx) {
            const uint2* x = hi_m + (size_t) (4 * hidx) * (size_t) kt_stride;
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int g = 0; g < G_MAX; ++g) v[i][g] = __ldg(x + i * kt_stride + t_off[g]);
        };
        if constexpr (AHEAD) load_ahead(hvb[0], 2 * b0);
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            uint32_t dh0[G_MAX][2] = {};
            uint32_t dh1[G_MAX][2] = {};
#pragma unroll (AHEAD ? 2 : 1)
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                if constexpr (AHEAD)
                    if (has_next) load_ahead(hvb[half ^ 1], 2 * b + half + 1);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = sm.wsmem[warp][stage];
                const uint2* xh_i = hi_m + (size_t) (8 * b + 4 * half) * (size_t) kt_stride;
#pragma unroll (AHEAD ? 4 : 1)
                for (int i = 0; i < 4; ++i) {
                    uint2 hv[G_MAX];
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) {
                        if constexpr (AHEAD) hv[g] = hvb[half][i][g];
                        else hv[g] = __ldg(xh_i + t_off[g]);
                    }
                    xh_i += kt_stride;
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], af[4];
                    lw.load(t0, w0);
                    Policy::frag(lw, w0, pp, af);
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) mma16816_f16(dh0[g], af, hv[g].x, hv[g].y);
                    lw.load(t1, w0);
                    Policy::frag(lw, w0, pp, af);
#pragma unroll
                    for (int g = 0; g < G_MAX; ++g) mma16816_f16(dh1[g], af, hv[g].x, hv[g].y);
                }
                __syncwarp();
                stage ^= 1;
            }
            const float* inv_b = inv_m + (size_t) b * (size_t) a.T;
#pragma unroll
            for (int g = 0; g < G_MAX; ++g) {
                const int c0 = min(tok0 + 8 * g + 2 * tig, a.T - 1);
                const int c1 = min(tok0 + 8 * g + 2 * tig + 1, a.T - 1);
                fold_f16_block(rh0[g], rh1[g], dh0[g], dh1[g], __ldg(inv_b + c0), __ldg(inv_b + c1));
            }
        }
    }
    // Signal dependents only after the K-loop: launching them earlier parks their blocks on SM slots while they wait.
    bk::pdl_launch_dependents();
    __syncthreads();
    const int n_tok = min(T_MAX, a.T - tok0);
#pragma unroll
    for (int g = 0; g < G_MAX; ++g) {
        const int lc0 = 8 * g + 2 * tig, lc1 = lc0 + 1;
        if (lc0 < n_tok) {
            sm.part[0][warp][lc0][gid] = rh0[g][0];
            sm.part[0][warp][lc0][gid + 8] = rh0[g][2];
            sm.part[1][warp][lc0][gid] = rh1[g][0];
            sm.part[1][warp][lc0][gid + 8] = rh1[g][2];
        }
        if (lc1 < n_tok) {
            sm.part[0][warp][lc1][gid] = rh0[g][1];
            sm.part[0][warp][lc1][gid + 8] = rh0[g][3];
            sm.part[1][warp][lc1][gid] = rh1[g][1];
            sm.part[1][warp][lc1][gid + 8] = rh1[g][3];
        }
    }
    __syncthreads();
    float* om = a.out + (size_t) m * (size_t) a.T * (size_t) a.rows;
    for (int idx = (int) threadIdx.x; idx < 32 * n_tok; idx += 32 * kDecodeWarps) {
        const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
        float v = sm.part[s2][0][c][o16];
#pragma unroll
        for (int w = 1; w < kDecodeWarps; ++w) v += sm.part[s2][w][c][o16];
        om[(size_t) (tok0 + c) * (size_t) a.rows + 32 * pb + o] = v;
    }
}

template<class Policy>
__global__ void __launch_bounds__(32 * kDecodeWarps, 4) stq_dense_ws16_kernel(DenseRowsArgs a) {
    alignas(16) __shared__ Ws4Smem<16> sm;
    ws4_stage<2, 16, true, Policy>(a, blockIdx.x, 0u, threadIdx.x >> 5, threadIdx.x & 31, sm);
}

template<class Policy>
__global__ void __launch_bounds__(32 * kDecodeWarps, 4) stq_dense_ws32_kernel(DenseRowsArgs a) {
    alignas(16) __shared__ Ws4Smem<32> sm;
    ws4_stage<4, 32, false, Policy>(a, blockIdx.x, blockIdx.y, threadIdx.x >> 5, threadIdx.x & 31, sm);
}

__device__ __forceinline__ void ws_pair_sync(int slice) {
    switch (slice) {
        case 0: asm volatile("barrier.sync 1, 64;" ::: "memory"); break;
        case 1: asm volatile("barrier.sync 2, 64;" ::: "memory"); break;
        case 2: asm volatile("barrier.sync 3, 64;" ::: "memory"); break;
        default: asm volatile("barrier.sync 4, 64;" ::: "memory"); break;
    }
}

// ---- WS32 pair (T = 17..32, wide outputs): 8 warps over two 32-row bands --------------------------------------------
// Warps 0..3 and 4..7 hold the same four K-slices for the first and the second band. Both bands multiply the same
// activations, so a K-slice's two warps copy them to shared memory once, half each, while the half K-block before them
// is multiplied: no warp waits on global memory at a tile. Each warp reads and decodes its own band's weights and keeps
// the K partition and the fold order of ws16.
struct Ws32PairLoop {
    uint32_t wsmem[2 * kDecodeWarps][2][256];   // 16 KiB: the weights by warp and stage
    uint2 act[kDecodeWarps][2][4][4][32];       // 32 KiB: the activations by K-slice, stage, tile, token group and lane
};

union Ws32PairSmem {
    Ws32PairLoop k;
    float part[2][2][kDecodeWarps][32][16];     // 32 KiB, live after the K-loop: by band and its 16-row half
};

template<class Policy>
__device__ __forceinline__ void ws32_pair_stage(const DenseRowsArgs& a, unsigned bx, int warp, int lane,
                                                Ws32PairSmem& sm) {
    using LW = typename Policy::LW;
    const int pbands = a.rows / 32, slice = warp & (kDecodeWarps - 1), side = warp / kDecodeWarps;
    const int m = 2 * (int) bx / pbands, pb0 = 2 * (int) bx % pbands, pb = pb0 + side;
    const int n = Policy::rate_n(a, m);
    const int W = n >> 1;
    const LW lw = Policy::make(lane, n);
    const PairParams pp{(m == 0) ? a.mult : a.mult1, (m == 0) ? a.mask0 : a.mask0_1, (m == 0) ? a.mask1 : a.mask1_1,
                        (m == 0) ? a.cw_mask : a.cw_mask1};
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int b0 = slice * nb / kDecodeWarps, b1 = (slice + 1) * nb / kDecodeWarps;
    const uint32_t* pair_tiles = (m == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) kt_n * (size_t) n;

    const uint64_t pol = ptx::evict_first_policy();
    auto issue_weights = [&](int stage, int hidx) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        uint4* dst4 = (uint4*) sm.k.wsmem[warp][stage];
        if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane, pol);
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32, pol);
        }
    };
    if (b0 < b1) {
        issue_weights(0, 2 * b0);
        cp_async_commit();
    }
    bk::pdl_wait();

    const int gid = lane >> 2, tig = lane & 3;
    const int kt_stride = a.T * 4;
    const uint2* __restrict__ hi_m = (const uint2*) a.hi + (size_t) m * (size_t) kt_n * (size_t) kt_stride + tig;
    const float* __restrict__ inv_m = a.inv + (size_t) m * (size_t) nb * (size_t) a.T;
    int t_off[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) t_off[g] = 4 * min(8 * g + gid, a.T - 1);
    // this warp's two of a half K-block's four tiles
    auto issue_acts = [&](int stage, int hidx) {
        const uint2* x = hi_m + (size_t) (4 * hidx + 2 * side) * (size_t) kt_stride;
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int g = 0; g < 4; ++g)
                cp_async_ca_8(&sm.k.act[slice][stage][2 * side + i][g][lane], x + i * kt_stride + t_off[g]);
    };

    float rh0[4][4] = {};
    float rh1[4][4] = {};

    if (b0 < b1) {
        int stage = 0;
        issue_acts(0, 2 * b0);
        cp_async_commit();
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            uint32_t dh0[4][2] = {};
            uint32_t dh1[4][2] = {};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) {
                    issue_weights(stage ^ 1, 2 * b + half + 1);
                    issue_acts(stage ^ 1, 2 * b + half + 1);
                    cp_async_commit();
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                ws_pair_sync(slice);
                const uint32_t* cur = sm.k.wsmem[warp][stage];
#pragma unroll (Policy::kStatic ? 4 : 1)
                for (int i = 0; i < 4; ++i) {
                    uint2 hv[4];
#pragma unroll
                    for (int g = 0; g < 4; ++g) hv[g] = sm.k.act[slice][stage][i][g][lane];
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], af[4];
                    lw.load(t0, w0);
                    Policy::frag(lw, w0, pp, af);
#pragma unroll
                    for (int g = 0; g < 4; ++g) mma16816_f16(dh0[g], af, hv[g].x, hv[g].y);
                    lw.load(t1, w0);
                    Policy::frag(lw, w0, pp, af);
#pragma unroll
                    for (int g = 0; g < 4; ++g) mma16816_f16(dh1[g], af, hv[g].x, hv[g].y);
                }
                ws_pair_sync(slice);
                stage ^= 1;
            }
            const float* inv_b = inv_m + (size_t) b * (size_t) a.T;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int c0 = min(8 * g + 2 * tig, a.T - 1);
                const int c1 = min(8 * g + 2 * tig + 1, a.T - 1);
                fold_f16_block(rh0[g], rh1[g], dh0[g], dh1[g], __ldg(inv_b + c0), __ldg(inv_b + c1));
            }
        }
    }
    bk::pdl_launch_dependents();
    __syncthreads();
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int lc0 = 8 * g + 2 * tig, lc1 = lc0 + 1;
        if (lc0 < a.T) {
            sm.part[side][0][slice][lc0][gid] = rh0[g][0];
            sm.part[side][0][slice][lc0][gid + 8] = rh0[g][2];
            sm.part[side][1][slice][lc0][gid] = rh1[g][0];
            sm.part[side][1][slice][lc0][gid + 8] = rh1[g][2];
        }
        if (lc1 < a.T) {
            sm.part[side][0][slice][lc1][gid] = rh0[g][1];
            sm.part[side][0][slice][lc1][gid + 8] = rh0[g][3];
            sm.part[side][1][slice][lc1][gid] = rh1[g][1];
            sm.part[side][1][slice][lc1][gid + 8] = rh1[g][3];
        }
    }
    __syncthreads();
    float* om = a.out + (size_t) m * (size_t) a.T * (size_t) a.rows;
    for (int idx = (int) threadIdx.x; idx < 64 * a.T; idx += 32 * 2 * kDecodeWarps) {
        const int c = idx >> 6, o = idx & 63, sd = o >> 5, s2 = (o >> 4) & 1, o16 = o & 15;
        float v = sm.part[sd][s2][0][c][o16];
#pragma unroll
        for (int w = 1; w < kDecodeWarps; ++w) v += sm.part[sd][s2][w][c][o16];
        om[(size_t) c * (size_t) a.rows + 32 * pb0 + o] = v;
    }
}

template<class Policy>
__global__ void __launch_bounds__(32 * 2 * kDecodeWarps, 2) stq_dense_ws32_pair_kernel(DenseRowsArgs a) {
    alignas(16) __shared__ Ws32PairSmem sm;
    ws32_pair_stage<Policy>(a, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, sm);
}

// ---- WS64 (T = 33..64): 8 warps, one weight read per 32-row band --------------------------------
// Warps 0..3 and 4..7 hold the same four K-slices for tokens 0..31 and 32..63. The first warp of each K-slice pair
// loads the weight half-block into shared memory; both warps consume it and keep the per-warp G_MAX = 4 register
// footprint, the 4-slice K partition and the reduction order of ws32. Tiles are read once instead of once per
// grid.y block. The pair also splits the weight-fragment decode of each half K-block: each warp decodes two of the
// four tiles and both read the decoded fragments from shared memory, so the trellis lookup work is paid once.
struct Ws8Shared {
    uint32_t wsmem[kDecodeWarps][2][256];     // 8 KiB, shared by the two token halves of each K-slice
    uint32_t dec[kDecodeWarps][4][2][32][4];  // 16 KiB: decoded mma A fragments by K-slice, tile, half and lane
};

union Ws8Smem {
    Ws8Shared k;
    float part[2][kDecodeWarps][64][16];    // 32 KiB, live after the K-loop
};

template<class Policy>
__device__ __forceinline__ void ws8_stage(const DenseRowsArgs& a, unsigned bx, int warp, int lane, Ws8Smem& sm) {
    using LW = typename Policy::LW;
    const int pbands = a.rows / 32, m = (int) bx / pbands, pb = (int) bx % pbands;
    const int slice = warp & (kDecodeWarps - 1), tok_half = warp / kDecodeWarps;
    const int tok0 = tok_half * 32;
    const int n = Policy::rate_n(a, m);
    const int W = n >> 1;
    const LW lw = Policy::make(lane, n);
    const PairParams pp{(m == 0) ? a.mult : a.mult1, (m == 0) ? a.mask0 : a.mask0_1, (m == 0) ? a.mask1 : a.mask1_1,
                        (m == 0) ? a.cw_mask : a.cw_mask1};
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int b0 = slice * nb / kDecodeWarps, b1 = (slice + 1) * nb / kDecodeWarps;
    const uint32_t* pair_tiles = (m == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) kt_n * (size_t) n;

    // With mixed rates no register is left to keep the policy in: it is made at each use.
    const uint64_t kept = Policy::kStatic ? ptx::evict_first_policy() : 0;
    auto issue_half = [&](int stage, int hidx) {
        const uint64_t pol = Policy::kStatic ? kept : ptx::evict_first_policy();
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        uint4* dst4 = (uint4*) sm.k.wsmem[slice][stage];
        if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane, pol);
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32, pol);
        }
        cp_async_commit();
    };
    const bool leader = tok_half == 0;
    if (leader && b0 < b1) issue_half(0, 2 * b0);
    bk::pdl_wait();

    const int gid = lane >> 2, tig = lane & 3;
    const int kt_stride = a.T * 4;
    const uint2* __restrict__ hi_m =
        (const uint2*) a.hi + (size_t) m * (size_t) kt_n * (size_t) kt_stride + tig;
    const float* __restrict__ inv_m = a.inv + (size_t) m * (size_t) nb * (size_t) a.T;
    int t_off[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) t_off[g] = 4 * min(tok0 + 8 * g + gid, a.T - 1);

    float rh0[4][4] = {};
    float rh1[4][4] = {};

    if (b0 < b1) {
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            uint32_t dh0[4][2] = {};
            uint32_t dh1[4][2] = {};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next && leader) issue_half(stage ^ 1, 2 * b + half + 1);
                if (leader) {
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                }
                ws_pair_sync(slice);
                const uint32_t* cur = sm.k.wsmem[slice][stage];
                // Each warp decodes two of the half-block's four tiles; both use all four decoded fragments.
                const int i0 = tok_half * 2;
#pragma unroll
                for (int ii = 0; ii < 2; ++ii) {
                    const int i = i0 + ii;
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], af[4];
                    lw.load(t0, w0);
                    Policy::frag(lw, w0, pp, af);
                    *reinterpret_cast<uint4*>(&sm.k.dec[slice][i][0][lane][0]) = make_uint4(af[0], af[1], af[2], af[3]);
                    lw.load(t1, w0);
                    Policy::frag(lw, w0, pp, af);
                    *reinterpret_cast<uint4*>(&sm.k.dec[slice][i][1][lane][0]) = make_uint4(af[0], af[1], af[2], af[3]);
                }
                ws_pair_sync(slice);
                const uint2* xh_i = hi_m + (size_t) (8 * b + 4 * half) * (size_t) kt_stride;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint2 hv[4];
#pragma unroll
                    for (int g = 0; g < 4; ++g) hv[g] = __ldg(xh_i + t_off[g]);
                    xh_i += kt_stride;
                    const uint4 a0 = *reinterpret_cast<const uint4*>(&sm.k.dec[slice][i][0][lane][0]);
                    const uint32_t (&af0)[4] = *reinterpret_cast<const uint32_t (*)[4]>(&a0);
#pragma unroll
                    for (int g = 0; g < 4; ++g) mma16816_f16(dh0[g], af0, hv[g].x, hv[g].y);
                    const uint4 a1 = *reinterpret_cast<const uint4*>(&sm.k.dec[slice][i][1][lane][0]);
                    const uint32_t (&af1)[4] = *reinterpret_cast<const uint32_t (*)[4]>(&a1);
#pragma unroll
                    for (int g = 0; g < 4; ++g) mma16816_f16(dh1[g], af1, hv[g].x, hv[g].y);
                }
                ws_pair_sync(slice);
                stage ^= 1;
            }
            const float* inv_b = inv_m + (size_t) b * (size_t) a.T;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int c0 = min(tok0 + 8 * g + 2 * tig, a.T - 1);
                const int c1 = min(tok0 + 8 * g + 2 * tig + 1, a.T - 1);
                fold_f16_block(rh0[g], rh1[g], dh0[g], dh1[g], __ldg(inv_b + c0), __ldg(inv_b + c1));
            }
        }
    }
    bk::pdl_launch_dependents();
    __syncthreads();
    const int n_tok = min(64, a.T);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int lc0 = tok0 + 8 * g + 2 * tig, lc1 = lc0 + 1;
        if (lc0 < n_tok) {
            sm.part[0][slice][lc0][gid] = rh0[g][0];
            sm.part[0][slice][lc0][gid + 8] = rh0[g][2];
            sm.part[1][slice][lc0][gid] = rh1[g][0];
            sm.part[1][slice][lc0][gid + 8] = rh1[g][2];
        }
        if (lc1 < n_tok) {
            sm.part[0][slice][lc1][gid] = rh0[g][1];
            sm.part[0][slice][lc1][gid + 8] = rh0[g][3];
            sm.part[1][slice][lc1][gid] = rh1[g][1];
            sm.part[1][slice][lc1][gid + 8] = rh1[g][3];
        }
    }
    __syncthreads();
    float* om = a.out + (size_t) m * (size_t) a.T * (size_t) a.rows;
    for (int idx = (int) threadIdx.x; idx < 32 * n_tok; idx += 32 * 2 * kDecodeWarps) {
        const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
        float v = sm.part[s2][0][c][o16];
#pragma unroll
        for (int w = 1; w < kDecodeWarps; ++w) v += sm.part[s2][w][c][o16];
        om[(size_t) c * (size_t) a.rows + 32 * pb + o] = v;
    }
}

template<class Policy>
__global__ void __launch_bounds__(32 * 2 * kDecodeWarps, 2) stq_dense_ws64_kernel(DenseRowsArgs a) {
    alignas(16) __shared__ Ws8Smem sm;
    ws8_stage<Policy>(a, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, sm);
}

template<class Kernel>
void launch_ws_grid(Kernel kernel, dim3 grd, dim3 blk, int blk_per_sm, cudaStream_t st, const DenseRowsArgs& a) {
    // Same sub-wave PDL load-imbalance guard as stq_dense.cu (launch_t8_grid): grids smaller than 1 full
    // wave (sm_count * blk_per_sm) launch plain so all SMs receive an even share of blocks.
    const unsigned wave = (unsigned) current_device_sm_count() * (unsigned) blk_per_sm;
    if (grd.x * grd.y < wave) {
        (void) bk::pdl_consume_plain();
        kernel<<<grd, blk, 0, st>>>(a);
    } else {
        bk::launch_pdl(kernel, grd, blk, 0, st, a);
    }
}

struct LaunchWs16 {
    static constexpr bool kCompact = true;
    template<class Policy>
    static void run(dim3 grd, dim3 blk, int blk_per_sm, cudaStream_t st, const DenseRowsArgs& a) {
        launch_ws_grid(stq_dense_ws16_kernel<Policy>, grd, blk, blk_per_sm, st, a);
    }
};
struct LaunchWs32 {
    static constexpr bool kCompact = false;
    template<class Policy>
    static void run(dim3 grd, dim3 blk, int blk_per_sm, cudaStream_t st, const DenseRowsArgs& a) {
        launch_ws_grid(stq_dense_ws32_kernel<Policy>, grd, blk, blk_per_sm, st, a);
    }
};
struct LaunchWs32Pair {
    static constexpr bool kCompact = true;
    template<class Policy>
    static void run(dim3 grd, dim3 blk, int blk_per_sm, cudaStream_t st, const DenseRowsArgs& a) {
        launch_ws_grid(stq_dense_ws32_pair_kernel<Policy>, grd, blk, blk_per_sm, st, a);
    }
};
struct LaunchWs64 {
    static constexpr bool kCompact = true;
    template<class Policy>
    static void run(dim3 grd, dim3 blk, int blk_per_sm, cudaStream_t st, const DenseRowsArgs& a) {
        launch_ws_grid(stq_dense_ws64_kernel<Policy>, grd, blk, blk_per_sm, st, a);
    }
};

template<class Launcher>
void dispatch_ws(const DenseRowsArgs& a, dim3 grd, dim3 blk, int blk_per_sm, cudaStream_t st) {
    if (a.cb) {
        switch (mul1_kind(a.n / 8)) {   // a.n is rate_words = 8 k2; mul1_kind takes k2
            case 1: Launcher::template run<Mul1WsPolicy<1>>(grd, blk, blk_per_sm, st, a); break;
            case 2: Launcher::template run<Mul1WsPolicy<2>>(grd, blk, blk_per_sm, st, a); break;
            default: Launcher::template run<Mul1WsPolicy<3>>(grd, blk, blk_per_sm, st, a); break;
        }
    } else if (a.n_mat == 2 && a.n != a.n1) {
        // Mixed-rate dual: stq_dense_swiglu / stq_dense_mlp keep both rates within one Dyn bucket.
        if (a.n <= 42 && a.n1 <= 42) Launcher::template run<DynWsPolicy<1>>(grd, blk, blk_per_sm, st, a);
        else Launcher::template run<DynWsPolicy<2>>(grd, blk, blk_per_sm, st, a);
    } else {
        // Static rates: the hot 40..64 (the -v2 packs' 46..62 among them); every other rate runs dynamic.
        switch (a.n) {
            case 40: Launcher::template run<StaticWsPolicy<40, Launcher::kCompact>>(grd, blk, blk_per_sm, st, a); break;
            case 42: Launcher::template run<StaticWsPolicy<42, Launcher::kCompact>>(grd, blk, blk_per_sm, st, a); break;
            case 44: Launcher::template run<StaticWsPolicy<44, Launcher::kCompact>>(grd, blk, blk_per_sm, st, a); break;
            case 46: Launcher::template run<StaticWsPolicy<46, Launcher::kCompact>>(grd, blk, blk_per_sm, st, a); break;
            case 48: Launcher::template run<StaticWsPolicy<48, Launcher::kCompact>>(grd, blk, blk_per_sm, st, a); break;
            case 50: Launcher::template run<StaticWsPolicy<50, Launcher::kCompact>>(grd, blk, blk_per_sm, st, a); break;
            case 52: Launcher::template run<StaticWsPolicy<52, Launcher::kCompact>>(grd, blk, blk_per_sm, st, a); break;
            case 54: Launcher::template run<StaticWsPolicy<54, Launcher::kCompact>>(grd, blk, blk_per_sm, st, a); break;
            case 56: Launcher::template run<StaticWsPolicy<56, Launcher::kCompact>>(grd, blk, blk_per_sm, st, a); break;
            case 58: Launcher::template run<StaticWsPolicy<58, Launcher::kCompact>>(grd, blk, blk_per_sm, st, a); break;
            case 60: Launcher::template run<StaticWsPolicy<60, Launcher::kCompact>>(grd, blk, blk_per_sm, st, a); break;
            case 62: Launcher::template run<StaticWsPolicy<62, Launcher::kCompact>>(grd, blk, blk_per_sm, st, a); break;
            case 64: Launcher::template run<StaticWsPolicy<64, Launcher::kCompact>>(grd, blk, blk_per_sm, st, a); break;
            default:
                if (a.n <= 42) Launcher::template run<DynWsPolicy<1>>(grd, blk, blk_per_sm, st, a);
                else Launcher::template run<DynWsPolicy<2>>(grd, blk, blk_per_sm, st, a);
                break;
        }
    }
}

}  // namespace

void launch_dense_ws(const DenseRowsArgs& a, cudaStream_t st) {
    const unsigned gx = (unsigned) (a.n_mat * (a.rows / 32));
    if (a.T <= 16) {
        dispatch_ws<LaunchWs16>(a, dim3(gx, 1u), dim3(32 * kDecodeWarps), 4, st);
    } else if (a.T <= 32) {
        // A band pair shares its activation reads, but below a full wave its coarser blocks leave SMs uneven.
        const unsigned pair_wave = 2u * (unsigned) current_device_sm_count();
        if (a.rows % 64 == 0 && gx / 2 >= pair_wave)
            dispatch_ws<LaunchWs32Pair>(a, dim3(gx / 2, 1u), dim3(32 * 2 * kDecodeWarps), 2, st);
        else dispatch_ws<LaunchWs32>(a, dim3(gx, 1u), dim3(32 * kDecodeWarps), 4, st);
    } else {
        dispatch_ws<LaunchWs64>(a, dim3(gx, 1u), dim3(32 * 2 * kDecodeWarps), 2, st);
    }
}

}  // namespace basalt::kernels::stq_detail
