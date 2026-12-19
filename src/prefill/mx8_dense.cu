// src/prefill/mx8_dense.cu - see include/basalt/prefill/mx8_dense.hpp.
// The schedule is i8_gemm's (NInfer's row-scaled A8 TMA schedule, Apache-2.0: see THIRD_PARTY_LICENSES): one producer
// warp streams TMA tiles through a two-stage mbarrier ring, the consumer warps accumulate the whole K in registers, one
// CTA per SM loops over the output tiles (tokens fastest), so a tile's epilogue runs under the next tile's first loads.
//
// The weights stay in the pack's 132-byte blocks. A tiled TMA box must start on a 16-byte boundary of the row, and block
// kt starts at byte 132 kt, 4 kt mod 16 past one: a stage is one block (128 K), its weight box 144 bytes x 128 rows from
// that boundary, unswizzled, so a row's stage holds the block's scale word at 4 kt mod 16 and its codes 4 bytes on; the
// B fragments are 4-byte reads at that offset (a 144-byte row pitch, 4 banks apart: the eight rows of a fragment hit
// distinct banks). The weight rows' boxes are 12.5% wider than their codes, so two stages of 128 x 256 tiles do not fit
// in the shared memory one CTA may opt into: the tile is 192 tokens x 128 rows (the activations a 128-byte-swizzled box of 128 x 192, ldmatrix); twelve
// consumer warps, 6 (tokens) x 2 (rows), each 32 x 64. The activations' scale words (a word per 128 values of a token)
// are read by the consumers a stage ahead into registers.
//
// The mma is moe_mxfp8's: kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32, the activations A (m16) and the weight
// rows B (n8), byte KS of each 4-scale word for k32 step KS; an output's chain is K in order from zero, so its bits are
// moe_mxfp8::run's. A weight scale byte 0xFF (NaN; the converter never writes one) is read as 0x00, 2^-127, as moe_mxfp8
// reads it.
//
// The ldmatrix, mbarrier and TMA primitives and the quad transpose are fp8_tma/common.cuh's.
#include "basalt/prefill/mx8_dense.hpp"

#include "basalt/kernels/fp8_tma/common.cuh"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

#include "basalt/log.hpp"

namespace basalt::prefill::mxfp8 {
namespace {
namespace ft = basalt::kernels::fp8_tma;

constexpr int BR = 128, BK = 128, ST = 2;            // weight rows, K per stage (one block), stages
constexpr int BLK = 132;                              // sizeof(block_mxfp8)
constexpr int BW = 144;                               // a weight row's bytes in a stage
constexpr int WGT = ST * BR * BW;
// A tile of BT tokens: WT x WR consumer warps, each BT / WT tokens x BR / WR rows
template <int BT_, int WT_, int WR_>
struct Cfg {
    static constexpr int BT = BT_, WT = WT_, WR = WR_;
    static constexpr int NT = WT * WR * 32 + 32;                 // the consumers, then the producer warp
    static constexpr int WTOK = BT / WT, WROW = BR / WR;
    static constexpr int MT = WTOK / 16, MR = WROW / 8;          // a warp's mma tiles
    static constexpr int ACT = ST * BT * BK;
    static constexpr int SMEM = ACT + WGT + 2 * ST * 8;          // the stages, the ring's barriers
    static_assert(SMEM <= 99 * 1024 && MR % 4 == 0 && WTOK % 16 == 0, "one CTA an SM; the BF16 runs store four row pairs at a time");
    static_assert(ACT % 1024 == 0 && (BR * BW) % 128 == 0, "the boxes land 128-byte aligned (the swizzled ones 1024)");
};
// 192 tokens, 12 consumer warps 6 x 2 at 32 x 64 (Cfg keeps the tile's derived sizes and their checks in one place)
using Tile = Cfg<192, 6, 2>;

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8 dense: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor's size");

struct Seg {
    void* dst;
    int64_t ld;
    int rows, tile0;
    int wide;           // the epilogue stores 16-byte runs
};
struct Args {
    TmaDesc tm[1 + kDenseMaxOut];   // the activation codes, then each segment's weight codes
    Seg seg[kDenseMaxOut];
    const uint8_t* a_scale;         // [tokens][cols / 32] UE8M0
    int nseg, ntok, tok_tiles, row_tiles, group, k_tiles, tiles, bf16;   // k_tiles: blocks (128 K) a row
};

// moe_mxfp8's mma: byte `bid` of each thread's scale word scales k32 step bid
__device__ __forceinline__ void mma_mx(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, unsigned sfa, unsigned sfb,
                                       unsigned short bid) {
    constexpr unsigned short tid = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(bid), "h"(tid), "r"(sfb),
                   "h"(bid), "h"(tid));
}
// the TMA 128-byte swizzle of a [rows][128] tile
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }

// The whole product for the tiles of CTA `cta` of `ctas` (tiles cta, cta + ctas, ...): the producer warp's copies, the consumers'
// mma chains and stores. `raw`: the dynamic shared memory, 1024-byte aligned (the 128-byte swizzle's atoms).
template <class C>
__device__ __forceinline__ void dense_tiles(const Args& p, int cta, int ctas, unsigned char* raw) {
    constexpr int BT = C::BT, WT = C::WT, WR = C::WR, NT = C::NT, WTOK = C::WTOK, WROW = C::WROW, MT = C::MT, MR = C::MR;
    constexpr int ACT = C::ACT;
    unsigned char* act = raw;
    unsigned char* wt = raw + ACT;
    std::uint64_t* full = reinterpret_cast<std::uint64_t*>(raw + ACT + WGT);
    std::uint64_t* empty = full + ST;
    // tile b: its segment, first weight row and first token. The raster: p.group token tiles at a time, token tiles
    // fastest inside the group, then the next row tile; the group's activations stay in L2 while every row tile sweeps
    // by, so each weight is read once a group and each activation once
    const auto tile = [&](int b, int& si, int& row0, int& tok0) {
        const int first = b / (p.group * p.row_tiles) * p.group;
        const int gsz = min(p.group, p.tok_tiles - first), in = b - first * p.row_tiles;
        const int rt = in / gsz, tt = first + in % gsz;
        si = 0;
        for (int i = 1; i < p.nseg; ++i)
            if (rt >= p.seg[i].tile0) si = i;
        row0 = (rt - p.seg[si].tile0) * BR;
        tok0 = tt * BT;
    };
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < ST; ++s) {
            ft::cta_mbarrier_init(full + s, 1);
            ft::cta_mbarrier_init(empty + s, WT * WR);
        }
        ft::cta_mbarrier_fence_init();
    }
    __syncthreads();
    if (threadIdx.x >= NT - 32) {
        // the producer warp's first lane: the tensor copies; the ring's slot and phase run on across tiles
        if (threadIdx.x != NT - 32) return;
        int n = 0;
        for (int b = cta; b < p.tiles; b += ctas) {
            int si, row0, tok0;
            tile(b, si, row0, tok0);
            for (int kt = 0; kt < p.k_tiles; ++kt, ++n) {
                const int st = n % ST;
                ft::cta_mbarrier_wait(empty + st, 1u ^ ((n / ST) & 1u));
                ft::cta_mbarrier_arrive_expect_tx(full + st, BT * BK + BR * BW);   // a box past the tensor counts whole (zero filled)
                ft::tma_load_2d(act + st * BT * BK, reinterpret_cast<const CUtensorMap*>(&p.tm[0]), kt * BK, tok0, full + st);
                ft::tma_load_2d(wt + st * BR * BW, reinterpret_cast<const CUtensorMap*>(&p.tm[1 + si]), (kt * BLK) & ~15, row0,
                                full + st);
            }
        }
        return;
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wtk = warp / WR, wrw = warp % WR;
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int g = lane >> 2, q = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | g;   // the token whose scale this thread hands the mma (moe_mxfp8's)
    const int a_words = p.k_tiles;               // scale words a token
    int n = 0;
    for (int b = cta; b < p.tiles; b += ctas) {
        int si, row0, tok0;
        tile(b, si, row0, tok0);
        // this thread's tokens' scale words: tok_a + 16 mt (a token past the call: a zero word)
        const int tok_a = tok0 + wtk * WTOK + sfa_row;
        const unsigned* sa_ptr = reinterpret_cast<const unsigned*>(p.a_scale) + (int64_t) tok_a * a_words;
        const int sa_live = min(max((p.ntok - tok_a + 15) / 16, 0), MT);   // mt < sa_live: the token is in the call
        unsigned sfa_next[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) sfa_next[mt] = mt < sa_live ? __ldg(sa_ptr + mt * 16 * a_words) : 0u;
        float acc[MT][MR][4] = {};
        for (int kt = 0; kt < p.k_tiles; ++kt, ++n) {
            const int st = n % ST;
            unsigned sfa[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                sfa[mt] = sfa_next[mt];
                if (kt + 1 < p.k_tiles) sfa_next[mt] = mt < sa_live ? __ldg(sa_ptr + mt * 16 * a_words + kt + 1) : 0u;
            }
            ft::cta_mbarrier_wait(full + st, (n / ST) & 1u);
            const unsigned char* as = act + st * BT * BK;
            // this warp's 64 weight rows of the stage, row g of each 8-row tile: the scale word at 4 kt mod 16
            const unsigned char* ws = wt + st * BR * BW + (wrw * WROW + g) * BW + ((kt * BLK) & 15);
            unsigned sfb[MR];
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const unsigned v = *reinterpret_cast<const uint32_t*>(ws + mr * 8 * BW);
                sfb[mr] = v & ~__vcmpeq4(v, 0xffffffffu);   // a NaN scale byte (0xFF) as 0x00, as moe_mxfp8 takes it
            }
            unsigned af[2][MT][4], bf[2][MR][2];
            auto load = [&](int ks, unsigned (&a)[MT][4], unsigned (&bb)[MR][2]) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    ft::ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                                    ft::smem_addr(as + sw(wtk * WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    const unsigned char* r = ws + mr * 8 * BW + 4 + ks * 32 + 4 * q;
                    bb[mr][0] = *reinterpret_cast<const uint32_t*>(r);
                    bb[mr][1] = *reinterpret_cast<const uint32_t*>(r + 16);
                }
            };
            load(0, af[0], bf[0]);
#pragma unroll
            for (int ks = 0; ks < BK / 32; ++ks) {
                const int slot = ks & 1;
                if (ks + 1 < BK / 32) load(ks + 1, af[slot ^ 1], bf[slot ^ 1]);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int mr = 0; mr < MR; ++mr)
                        mma_mx(acc[mt][mr], af[slot][mt], bf[slot][mr][0], bf[slot][mr][1], sfa[mt], sfb[mr], (unsigned short) ks);
            }
            // the stage's reads (generic proxy) are ordered before the producer's async-proxy refill
            ft::cta_fence_reads_before_refill();
            __syncwarp();
            if (lane == 0) ft::cta_mbarrier_arrive(empty + st);
        }
        const Seg& sg = p.seg[si];
        const int rw = row0 + wrw * WROW;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk = tok0 + wtk * WTOK + mt * 16 + g + h * 8;
                if (sg.wide) {
                    // a token's 16-byte runs of columns: the quad transposes its pairs so a lane stores an 8-column
                    // group (BF16) or half of one (FP32) at once; every lane takes part
                    if (p.bf16) {
#pragma unroll
                        for (int j = 0; j < MR; j += 4) {
                            unsigned w[4];
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const __nv_bfloat162 v = __floats2bfloat162_rn(acc[mt][j + i][2 * h], acc[mt][j + i][2 * h + 1]);
                                w[i] = *reinterpret_cast<const unsigned*>(&v);
                            }
                            ft::quad_transpose(w, q);
                            const int r = rw + (j + q) * 8;
                            if (tk >= p.ntok || r >= sg.rows) continue;
                            *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(sg.dst) + (int64_t) tk * sg.ld + r) =
                                make_uint4(w[0], w[1], w[2], w[3]);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < MR; j += 2) {
                            const bool odd = (q & 1) != 0;
                            const float2 v0 = make_float2(acc[mt][j][2 * h], acc[mt][j][2 * h + 1]);
                            const float2 v1 = make_float2(acc[mt][j + 1][2 * h], acc[mt][j + 1][2 * h + 1]);
                            const float2 send = odd ? v0 : v1;
                            const float2 got =
                                make_float2(__shfl_xor_sync(0xffffffffu, send.x, 1), __shfl_xor_sync(0xffffffffu, send.y, 1));
                            const float4 o = odd ? make_float4(got.x, got.y, v1.x, v1.y) : make_float4(v0.x, v0.y, got.x, got.y);
                            const int r = rw + (j + odd) * 8 + 4 * (q >> 1);
                            if (tk >= p.ntok || r >= sg.rows) continue;
                            *reinterpret_cast<float4*>(static_cast<float*>(sg.dst) + (int64_t) tk * sg.ld + r) = o;
                        }
                    }
                    continue;
                }
                if (tk >= p.ntok) continue;
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    const int r = rw + mr * 8 + 2 * q;
                    if (r >= sg.rows) continue;
                    if (p.bf16)
                        *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(sg.dst) + (int64_t) tk * sg.ld + r) =
                            __floats2bfloat162_rn(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                    else
                        *reinterpret_cast<float2*>(static_cast<float*>(sg.dst) + (int64_t) tk * sg.ld + r) =
                            make_float2(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                }
            }
    }
}

template <class C>
__global__ void __launch_bounds__(C::NT, 1) dense_kernel(const __grid_constant__ Args p) {
    extern __shared__ __align__(1024) unsigned char raw[];
    dense_tiles<C>(p, (int) blockIdx.x, (int) gridDim.x, raw);
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}
// A [rows][pitch] byte matrix (`width` bytes of each row addressed) as a map with boxes of box_w bytes x box_rows.
void tmap(TmaDesc* out, const void* base, int64_t rows, int64_t width, int64_t pitch, int box_w, int box_rows,
          CUtensorMapSwizzle swz) {
    const EncodeFn f = encode_fn();
    CUtensorMap m{};
    const cuuint64_t dim[2] = {(cuuint64_t) width, (cuuint64_t) rows}, str[1] = {(cuuint64_t) pitch};
    const cuuint32_t box[2] = {(cuuint32_t) box_w, (cuuint32_t) box_rows}, es[2] = {1, 1};
    if (f == nullptr || f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, str, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "prefill mxfp8 dense: tensor map for a [%lld x %lld] matrix", (long long) rows,
                           (long long) width);
        std::exit(1);
    }
    std::memcpy(out, &m, sizeof m);
}
int sm_count() {
    static std::atomic<int> n[64];
    int dev = 0;
    cudaGetDevice(&dev);
    const int d = dev >= 0 && dev < 64 ? dev : 0;
    int v = n[d].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        if (v <= 0) v = 1;
        n[d].store(v, std::memory_order_relaxed);
    }
    return v;
}
int l2_bytes() {
    static std::atomic<int> n[64];
    int dev = 0;
    cudaGetDevice(&dev);
    const int d = dev >= 0 && dev < 64 ? dev : 0;
    int v = n[d].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceGetAttribute(&v, cudaDevAttrL2CacheSize, dev);
        if (v <= 0) v = 1 << 20;
        n[d].store(v, std::memory_order_relaxed);
    }
    return v;
}

}  // namespace

bool dense_fits(int64_t cols, const DenseOut* outs, int n) {
    if (n < 1 || n > kDenseMaxOut || cols <= 0 || cols % 512 != 0) return false;   // the row pitch a multiple of 16 bytes
    for (int i = 0; i < n; ++i) {
        const DenseOut& o = outs[i];
        if (o.rows <= 0 || o.rows % 128 != 0 || ((uintptr_t) o.w & 15) != 0 || ((uintptr_t) o.dst & 7) != 0 || o.ld_dst % 2 != 0 ||
            o.ld_dst < o.rows)
            return false;
    }
    return true;
}

namespace {
template <class C>
void launch(const DenseOut* outs, int n, int64_t cols, const void* act, int64_t tokens, bool bf16, void* stream) {
    static std::atomic<bool> raised[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        basalt::log::error("basalt", "prefill mxfp8 dense: device %d out of range", dev);
        std::exit(1);
    }
    if (!raised[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(dense_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) {
            basalt::log::error("basalt", "prefill mxfp8 dense: shared-memory opt-in failed");
            std::exit(1);
        }
        // the swizzled reads need the dynamic shared memory on a 1024-byte boundary; static shared memory in the kernel
        // that is not whole 1024-byte units could move it, so the kernel is checked once here, not on every load
        cudaFuncAttributes fa{};
        if (cudaFuncGetAttributes(&fa, dense_kernel<C>) != cudaSuccess || fa.sharedSizeBytes % 1024 != 0) {
            basalt::log::error("basalt", "prefill mxfp8 dense: %zu bytes of static shared memory break the 1024-byte base",
                               fa.sharedSizeBytes);
            std::exit(1);
        }
        raised[dev].store(true, std::memory_order_release);
    }
    constexpr int BT = C::BT;
    Args p{};
    const int64_t row_bytes = cols / 128 * BLK;   // a weight row's blocks
    tmap(&p.tm[0], act, tokens, cols, cols, BK, BT, CU_TENSOR_MAP_SWIZZLE_128B);
    int tiles = 0;
    for (int i = 0; i < n; ++i) {
        const DenseOut& o = outs[i];
        tmap(&p.tm[1 + i], o.w, o.rows, row_bytes, row_bytes, BW, BR, CU_TENSOR_MAP_SWIZZLE_NONE);
        Seg& sg = p.seg[i];
        sg.dst = o.dst;
        sg.ld = o.ld_dst;
        sg.rows = (int) o.rows;
        sg.tile0 = tiles;
        sg.wide = ((uintptr_t) o.dst & 15) == 0 && (o.ld_dst * (bf16 ? 2 : 4)) % 16 == 0;   // 16-byte runs
        tiles += (int) ((o.rows + BR - 1) / BR);
    }
    p.a_scale = static_cast<const uint8_t*>(act) + scale_off(tokens, cols);
    p.nseg = n;
    p.ntok = (int) tokens;
    p.tok_tiles = (int) ((tokens + BT - 1) / BT);
    p.k_tiles = (int) (cols / 128);
    p.bf16 = bf16 ? 1 : 0;
    p.row_tiles = tiles;
    p.tiles = tiles * p.tok_tiles;
    // the group's activation codes a quarter of the L2, every token tile when they all fit
    p.group = (int) std::max<int64_t>(1, std::min<int64_t>(p.tok_tiles, (int64_t) l2_bytes() / 4 / ((int64_t) BT * cols)));
    const int grid = std::min(p.tiles, sm_count());
    dense_kernel<C><<<(unsigned) grid, C::NT, C::SMEM, (cudaStream_t) stream>>>(p);
    ck("gemm");
}
}  // namespace

void dense(const DenseOut* outs, int n, int64_t cols, const void* act, int64_t tokens, bool bf16, void* stream) {
    if (tokens <= 0 || n <= 0) return;
    // tokens below 2^24 keeps the tile count (token tiles x row tiles) inside an int
    if (!dense_fits(cols, outs, n) || tokens >= (int64_t) 1 << 24 || ((uintptr_t) act & 15) != 0) {
        basalt::log::error("basalt", "prefill mxfp8 dense: %d outputs of %lld columns, %lld tokens", n, (long long) cols,
                           (long long) tokens);
        std::exit(1);
    }
    launch<Tile>(outs, n, cols, act, tokens, bf16, stream);
}

}  // namespace basalt::prefill::mxfp8
