// src/kernels/cuda/q8_mma.cu - see include/basalt/kernels/q8_mma.hpp.
//
// Adapted from NInfer (Neroued and contributors), Apache-2.0: src/ops/linear/kernels/q8/q8_a16_mma.cuh (q8_a16_mma_kernel),
// q8_schedule.cuh (Q8A16MmaSchedule) and the tile tables of src/ops/linear/split/q8/shapes/n6144_k2048.cu,
// src/ops/linear/swiglu/q8/shapes/n12288_k2048.cu and src/ops/dynamic_grouped_conv/add/add.cpp. The output here is FP32
// rows [token][row] in place of BF16, and the gate/up pair runs as two products.
#include "basalt/kernels/q8_mma.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels::q8mma {
namespace {

__device__ __forceinline__ int swizzle_xor_64(int row, int col) { return col ^ ((row & 7) << 3); }
__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async_cg(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void ldmatrix_x4(unsigned& a, unsigned& b, unsigned& c, unsigned& d, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(unsigned& a, unsigned& b, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

struct Segs {
    Seg s[kMaxSegs];
    int tile0[kMaxSegs];   // each segment's first row tile
    int n;
};

template <int BlockRows, int BlockTokens, int BlockK, int WarpRows, int WarpTokens, int ActivationStages, int MinBlocksPerSm>
struct Schedule {
    static constexpr int kBlockRows = BlockRows, kBlockTokens = BlockTokens, kBlockK = BlockK;
    static constexpr int kWarpRows = WarpRows, kWarpTokens = WarpTokens;
    static constexpr int kActivationStages = ActivationStages, kStages = 2, kMinBlocksPerSm = MinBlocksPerSm;
    static constexpr int kWarpGridRows = BlockRows / WarpRows, kWarpGridTokens = BlockTokens / WarpTokens;
    static constexpr int kThreads = kWarpGridRows * kWarpGridTokens * 32;
    static constexpr int kMmaRows = WarpRows / 16, kMmaTokens = WarpTokens / 8, kMmaKSteps = BlockK / 16;
    static constexpr int kScaleCacheBytes = 16;
    static constexpr int kSharedBytes =
        BlockRows * BlockK * 3 + ActivationStages * BlockTokens * BlockK * 2 + BlockRows * kScaleCacheBytes;
    static_assert(BlockRows % WarpRows == 0 && BlockTokens % WarpTokens == 0);
    static_assert(WarpRows % 16 == 0 && WarpTokens % 8 == 0);
    static_assert(BlockK == 64 || BlockK == 128);
    static_assert(kThreads <= 1024 && kSharedBytes <= 99 * 1024);
};

template <class Cfg>
__global__ __launch_bounds__(Cfg::kThreads, Cfg::kMinBlocksPerSm) void q8_a16_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const Segs segs, int k, int n) {
    // the block's matrix: the segments' row tiles follow each other along x
    int seg = 0;
    while (seg + 1 < segs.n && (int) blockIdx.x >= segs.tile0[seg + 1]) ++seg;
    const uint8_t* __restrict__ codes = segs.s[seg].codes;
    const uint8_t* __restrict__ scales = segs.s[seg].scales;
    float* __restrict__ y = segs.s[seg].y;
    const int m = segs.s[seg].rows;
    const int64_t ld_y = segs.s[seg].ld_y;
    constexpr int BM = Cfg::kBlockRows, BN = Cfg::kBlockTokens, BK = Cfg::kBlockK;
    constexpr int WM = Cfg::kWarpRows, WN = Cfg::kWarpTokens;
    constexpr int MT = Cfg::kMmaRows, NT = Cfg::kMmaTokens, KSUB = Cfg::kMmaKSteps;

    struct OperandStorage {
        alignas(16) __nv_bfloat16 weights[BM * BK];
        alignas(16) __nv_bfloat16 activations[Cfg::kActivationStages][BN * BK];
        alignas(16) uint8_t codes[BM * BK];
        alignas(16) uint8_t scales[BM * Cfg::kScaleCacheBytes];
    };
    extern __shared__ __align__(16) unsigned char scratch[];
    auto& shared = *reinterpret_cast<OperandStorage*>(scratch);
    auto& As = shared.weights;
    auto& Bs = shared.activations;
    auto& Cr = shared.codes;
    auto& Sr = shared.scales;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / Cfg::kWarpGridTokens;
    const int wn = warp % Cfg::kWarpGridTokens;
    const int gid = lane >> 2;
    const int lid = lane & 3;

    const int m0 = ((int) blockIdx.x - segs.tile0[seg]) * BM;
    const int n0 = (int) blockIdx.y * BN;
    const int kg = k / 32;

    float acc[MT][NT][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int a_mat = lane >> 3;
    const int a_rin = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin = lane & 7;
    const int b_koff = ((lane >> 3) & 1) << 3;

    auto stage_x = [&](int stage, int kt) {
        const int k0 = kt * BK;
#pragma unroll 1
        for (int item = tid; item < BN * (BK / 8); item += Cfg::kThreads) {
            const int nl = item / (BK / 8);
            const int k8 = item - nl * (BK / 8);
            const int nn = n0 + nl;
            cp_async_cg(&Bs[stage][nl * BK + swizzle_xor_64(nl, k8 * 8)], &x[(int64_t) (nn < n ? nn : 0) * k + k0 + k8 * 8],
                        nn < n ? 16 : 0);
        }
    };

    auto stage_w = [&](int kt) {
        constexpr int GROUPS = BK / 32;
        constexpr int SCALE_CACHE_TILES = 8 / GROUPS;
        const int g0 = kt * GROUPS;
#pragma unroll 1
        for (int item = tid; item < BM * (BK / 16); item += Cfg::kThreads) {
            const int row = item / (BK / 16);
            const int chunk = item - row * (BK / 16);
            const int grow = m0 + row;
            const bool valid = grow < m;
            cp_async_cg(&Cr[row * BK + chunk * 16], &codes[((int64_t) (valid ? grow : 0) * kg + g0) * 32 + chunk * 16],
                        valid ? 16 : 0);
        }
        if ((kt % SCALE_CACHE_TILES) == 0) {
            for (int row = tid; row < BM; row += Cfg::kThreads) {
                const int grow = m0 + row;
                const bool valid = grow < m;
                cp_async_cg(&Sr[row * Cfg::kScaleCacheBytes], &scales[((int64_t) (valid ? grow : 0) * kg + g0) * 2],
                            valid ? 16 : 0);
            }
        }
    };

    auto dequant_w = [&](int kt) {
        constexpr int GROUPS = BK / 32;
        constexpr int SCALE_CACHE_TILES = 8 / GROUPS;
        constexpr int kChunksPerRow = BK / 8;
        const int scale_tile_offset = (kt % SCALE_CACHE_TILES) * GROUPS * 2;
        for (int item = tid; item < BM * kChunksPerRow; item += Cfg::kThreads) {
            const int row = item / kChunksPerRow;
            const int chunk = item - row * kChunksPerRow;
            const int col = chunk * 8;
            const int gg = col >> 5;
            const float scale = __half2float(
                __ushort_as_half(*reinterpret_cast<const uint16_t*>(&Sr[row * Cfg::kScaleCacheBytes + scale_tile_offset + gg * 2])));
            const uint2 packed = *reinterpret_cast<const uint2*>(&Cr[row * BK + col]);
            union alignas(16) {
                uint4 raw;
                __nv_bfloat162 pair[4];
            } decoded;
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const unsigned word = (pair < 2 ? packed.x : packed.y) >> ((pair & 1) * 16);
                const int q0 = (int) (int8_t) (word & 0xffu);
                const int q1 = (int) (int8_t) ((word >> 8) & 0xffu);
                decoded.pair[pair] = __floats2bfloat162_rn((float) q0 * scale, (float) q1 * scale);
            }
            *reinterpret_cast<uint4*>(&As[row * BK + swizzle_xor_64(row, col)]) = decoded.raw;
        }
    };

    const int nkt = k / BK;
    stage_x(0, 0);
    stage_w(0);
    cp_commit();

#pragma unroll 1
    for (int kt = 0; kt < nkt; ++kt) {
        const int stage = kt % Cfg::kStages;
        cp_wait_all();
        __syncthreads();
        dequant_w(kt);
        __syncthreads();

        const int next = kt + 1;
        if (next < nkt) {
            if constexpr (Cfg::kActivationStages == Cfg::kStages) stage_x(next % Cfg::kStages, next);
            stage_w(next);
            cp_commit();
        }

        unsigned af[2][MT][4];
        unsigned bf[2][NT][2];
        auto load_fragments = [&](int slot, int ks) {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int ar = wm * WM + mi * 16 + a_rowoff;
                const int ac = ks * 16 + a_coloff;
                ldmatrix_x4(af[slot][mi][0], af[slot][mi][1], af[slot][mi][2], af[slot][mi][3],
                            smem_addr(&As[ar * BK + swizzle_xor_64(ar, ac)]));
            }
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int br = wn * WN + ni * 8 + b_rin;
                const int bc = ks * 16 + b_koff;
                ldmatrix_x2(bf[slot][ni][0], bf[slot][ni][1],
                            smem_addr(&Bs[Cfg::kActivationStages == 1 ? 0 : stage][br * BK + swizzle_xor_64(br, bc)]));
            }
        };

        load_fragments(0, 0);
#pragma unroll
        for (int ks = 0; ks < KSUB; ++ks) {
            const int slot = ks & 1;
            if (ks + 1 < KSUB) load_fragments(slot ^ 1, ks + 1);
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) mma_bf16(acc[mi][ni], af[slot][mi], bf[slot][ni][0], bf[slot][ni][1]);
        }

        if constexpr (Cfg::kActivationStages == 1) {
            if (next < nkt) {
                __syncthreads();
                stage_x(0, next);
                cp_commit();
            }
        }
    }

    const auto store = [&](int row, int token, float value) {
        if (row < m && token < n) y[(int64_t) token * ld_y + row] = value;
    };
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        const int r0 = m0 + wm * WM + mi * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            const int c0 = n0 + wn * WN + ni * 8 + 2 * lid;
            const float* a = acc[mi][ni];
            store(r0, c0, a[0]);
            store(r0, c0 + 1, a[1]);
            store(r0 + 8, c0, a[2]);
            store(r0 + 8, c0 + 1, a[3]);
        }
    }
}

struct Args {
    const Seg* segs;
    int nseg, k, n;
    const uint16_t* x;
    cudaStream_t s;
};

template <class Cfg>
void launch(const Args& a) {
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(q8_a16_mma_kernel<Cfg>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::kSharedBytes);
        attr = true;
    }
    Segs sg{};
    int tiles = 0;
    for (int i = 0; i < a.nseg; ++i) {
        sg.s[i] = a.segs[i];
        sg.tile0[i] = tiles;
        tiles += (int) ((a.segs[i].rows + Cfg::kBlockRows - 1) / Cfg::kBlockRows);
    }
    sg.n = a.nseg;
    const dim3 grid((unsigned) tiles, (unsigned) ((a.n + Cfg::kBlockTokens - 1) / Cfg::kBlockTokens));
    q8_a16_mma_kernel<Cfg><<<grid, Cfg::kThreads, Cfg::kSharedBytes, a.s>>>(reinterpret_cast<const __nv_bfloat16*>(a.x), sg,
                                                                           a.k, a.n);
}

using R32T64 = Schedule<32, 64, 64, 32, 16, 2, 3>;
using R32T80 = Schedule<32, 80, 64, 32, 16, 2, 3>;
using R32T96 = Schedule<32, 96, 64, 32, 16, 2, 2>;
using R32T128 = Schedule<32, 128, 64, 32, 16, 2, 2>;
using R64T64 = Schedule<64, 64, 64, 64, 16, 2, 2>;
using R64T96 = Schedule<64, 96, 64, 64, 16, 2, 2>;
using R64T128 = Schedule<64, 128, 64, 64, 16, 2, 2>;
using R128T64 = Schedule<128, 64, 64, 64, 16, 2, 2>;
using R128T80 = Schedule<128, 80, 64, 64, 16, 2, 2>;
using R64x32T64K128A1 = Schedule<64, 64, 128, 32, 16, 1, 2>;

// linear_split/q8/shapes/n6144_k2048.cu above 96 tokens
void split(const Args& a) {
    const int t = a.n;
    if (t <= 192) return launch<R32T64>(a);
    if (t <= 288) return launch<R64T96>(a);
    if (t <= 320) return launch<R64T64>(a);
    if (t <= 384) return launch<R64T128>(a);
    if (t <= 448) return launch<R128T64>(a);
    if (t <= 560) return launch<R128T80>(a);
    launch<R64T128>(a);
}

// linear_swiglu/q8/shapes/n12288_k2048.cu above 48 tokens
void swiglu(const Args& a) {
    const int t = a.n;
    if (t <= 64) return launch<R32T64>(a);
    if (t <= 80) return launch<R32T80>(a);
    if (t <= 96) return launch<R32T96>(a);
    if (t <= 128) return launch<R64T64>(a);
    if (t <= 192) return launch<R32T64>(a);
    if (t <= 240) return launch<R128T80>(a);
    if (t <= 255) return launch<R32T128>(a);
    if (t <= 256) return launch<R64T128>(a);
    if (t <= 264) return launch<R64T64>(a);
    if (t <= 288) return launch<R64T96>(a);
    if (t <= 320) return launch<R64T64>(a);
    if (t <= 384) return launch<R64T128>(a);
    if (t <= 448) return launch<R128T64>(a);
    if (t <= 512) return launch<R64T128>(a);
    if (t <= 560) return launch<R128T80>(a);
    launch<R64T128>(a);
}

}  // namespace

bool takes(Table t, int64_t K, int T) {
    if (K % 256 != 0 || K > (1 << 20)) return false;
    switch (t) {
    case Table::Split: return T > 96;
    case Table::SwiGLU: return T > 48;
    case Table::Projection: return T > 88;
    }
    return false;
}

void run(Table t, const Seg* segs, int n, int64_t K, const uint16_t* x, int T, void* stream) {
    const Args a{segs, n, (int) K, T, x, (cudaStream_t) stream};
    switch (t) {
    case Table::Split: split(a); break;
    case Table::SwiGLU: swiglu(a); break;
    case Table::Projection: launch<R64x32T64K128A1>(a); break;
    }
}

}  // namespace basalt::kernels::q8mma
