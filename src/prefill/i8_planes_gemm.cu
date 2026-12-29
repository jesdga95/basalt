// src/prefill/i8_planes_gemm.cu - bit-plane head GEMM (i8p.cuh, K = 2048, T > kGemvMaxT) for prefill/i8_gemm.
//
// Dual-ring bulk TMA streams flat 12 KiB hi6 + 4 KiB low copies per 32-row superblock K-group alongside 2D TMA
// activation tiles, decodes each superblock in place into 128-byte-swizzled int8 tiles, and feeds ping-pong ldmatrix +
// m16n8k32 tensor cores.
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/kernels/i8p.cuh"
#include "basalt/log.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace basalt::prefill::i8 {
namespace {

constexpr int BK = 128;

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap));

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "i8 gemm planes: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }
__device__ __forceinline__ float i8_value(int acc, float sa, float swv) { return __fmul_rn(__fmul_rn((float) acc, sa), swv); }

__device__ __forceinline__ void i8_store2(void* dst, int64_t ld, int tk, int r, float2 v, int epi) {
    if (epi == (int) Epilogue::StoreBF16) {
        *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(dst) + (int64_t) tk * ld + r) = __floats2bfloat162_rn(v.x, v.y);
        return;
    }
    float2* o = reinterpret_cast<float2*>(static_cast<float*>(dst) + (int64_t) tk * ld + r);
    if (epi == (int) Epilogue::Add) {
        const float2 prev = *o;
        v = make_float2(__fadd_rn(prev.x, v.x), __fadd_rn(prev.y, v.y));
    }
    *o = v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mb_init(unsigned long long* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned long long* b, unsigned phase) {
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n"
                 ::"r"(su(b)), "r"(phase), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void mb_arrive(unsigned long long* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su(b)) : "memory");
}
__device__ __forceinline__ void mb_expect(unsigned long long* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const TmaDesc* map, int k, int row, unsigned long long* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(su(dst)), "l"(map), "r"(k), "r"(row), "r"(su(bar)) : "memory");
}
__device__ __forceinline__ uint64_t evict_first_policy() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, unsigned bytes, unsigned long long* bar, uint64_t pol,
                                         bool evict) {
    if (evict)
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(su(dst)), "l"(src), "r"(bytes), "r"(su(bar)), "l"(pol) : "memory");
    else
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     ::"r"(su(dst)), "l"(src), "r"(bytes), "r"(su(bar)) : "memory");
}

template <class C>
__device__ __forceinline__ void consumers_sync() {
    asm volatile("bar.sync 1, %0;" ::"n"(C::NT - 32) : "memory");
}
#endif

template <int BT_, int BR_, int WT_, int WR_>
struct PCfg {
    static constexpr int BT = BT_, BR = BR_, WT = WT_, WR = WR_, NT = WT * WR * 32 + 32, ST = 2;
    static constexpr int WTOK = BT / WT, WROW = BR / WR, MT = WTOK / 16, MR = WROW / 8;
    static constexpr int ACT = ST * BT * BK, WGT = ST * BR * basalt::kernels::i8p::kGroup, SMEM = ACT + WGT + 4 * ST * 8;
    static_assert(WTOK % 16 == 0 && WROW % 8 == 0 && MR % 2 == 0 && BR == 2 * basalt::kernels::i8p::kSuperRows &&
                  NT - 32 == 256 && SMEM <= 99 * 1024);
};
using Planes32 = PCfg<32, 64, 2, 4>;
using Planes64 = PCfg<64, 64, 2, 4>;
using Planes128 = PCfg<128, 64, 4, 2>;

struct PlanesArgs {
    TmaDesc act_tm;
    const uint8_t* w;
    const float *a_scale, *w_scale;
    void* dst;
    int64_t ld;
    int rows, ntok, tok_tiles, row_tiles, group, epi;
};

template <class C>
__global__ void __launch_bounds__(C::NT, 1) gemm_planes_kernel(const __grid_constant__ PlanesArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    namespace i8p = basalt::kernels::i8p;
    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char *act = raw, *wt = raw + C::ACT;
    auto* w_full = reinterpret_cast<unsigned long long*>(raw + C::ACT + C::WGT);
    auto *w_empty = w_full + C::ST, *a_full = w_empty + C::ST, *a_empty = a_full + C::ST;
    const int tile = (int) blockIdx.x, first = tile / (p.group * p.row_tiles) * p.group;
    const int gsz = min(p.group, p.tok_tiles - first), in = tile - first * p.row_tiles;
    const int row0 = (in / gsz) * C::BR, tok0 = (first + in % gsz) * C::BT, sb0 = row0 / i8p::kSuperRows;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < C::ST; ++s) {
            mb_init(w_full + s, 1); mb_init(w_empty + s, C::WT * C::WR);
            mb_init(a_full + s, 1); mb_init(a_empty + s, C::WT * C::WR);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        if (threadIdx.x != 0) return;
        const uint64_t pol = evict_first_policy();
        const bool evict = p.tok_tiles == 1;
        int an = 0;
        for (int kg = 0; kg < i8p::kGroups; ++kg) {
            const int wst = kg & 1;
            mb_wait(w_empty + wst, 1u ^ ((kg >> 1) & 1u)); mb_expect(w_full + wst, C::BR * i8p::kGroup);
            unsigned char* wstage = wt + wst * (C::BR * i8p::kGroup);
#pragma unroll
            for (int u = 0; u < C::BR / i8p::kSuperRows; ++u) {
                const uint8_t* sbp = p.w + (size_t) (sb0 + u) * i8p::kSuperBytes;
                unsigned char* dst = wstage + u * (i8p::kSuperGroupHiBytes + i8p::kSuperGroupLowBytes);
                bulk_g2s(dst, sbp + (size_t) kg * i8p::kSuperGroupHiBytes, i8p::kSuperGroupHiBytes, w_full + wst, pol, evict);
                bulk_g2s(dst + i8p::kSuperGroupHiBytes, sbp + i8p::kSuperLowOff + (size_t) kg * i8p::kSuperGroupLowBytes,
                         i8p::kSuperGroupLowBytes, w_full + wst, pol, evict);
            }
#pragma unroll
            for (int kt_l = 0; kt_l < i8p::kGroupTiles; ++kt_l, ++an) {
                const int ast = an & 1;
                mb_wait(a_empty + ast, 1u ^ ((an >> 1) & 1u)); mb_expect(a_full + ast, C::BT * BK);
                tma2d(act + ast * C::BT * BK, &p.act_tm, (kg * i8p::kGroupTiles + kt_l) * BK, tok0, a_full + ast);
            }
        }
        return;
    }
    const int tid = threadIdx.x - 32, lane = tid & 31, warp = tid >> 5, wtk = warp / C::WR, wrw = warp % C::WR;
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;
    const int gid = lane >> 2, tid4 = lane & 3;
    const int dr0 = tid >> 4, dblk = tid & 15, dkt = dblk >> 2, dj = dblk & 3;
    auto read_sb = [&](const unsigned char* sb, uint32_t (&q0)[8], uint32_t (&q1)[8]) {
        const unsigned char* tb0 = sb + dr0 * i8p::kGroupHiBytes + dkt * i8p::kTileHiBytes;
        const i8p::Block b0{*reinterpret_cast<const uint4*>(tb0 + dj * 16),
                            *reinterpret_cast<const uint2*>(tb0 + 64 + dj * 8),
                            *reinterpret_cast<const uint2*>(sb + i8p::kSuperGroupHiBytes + dr0 * i8p::kGroupLowBytes + dblk * 8)};
        i8p::codes(b0, q0);
        const int dr1 = dr0 + 16;
        const unsigned char* tb1 = sb + dr1 * i8p::kGroupHiBytes + dkt * i8p::kTileHiBytes;
        const i8p::Block b1{*reinterpret_cast<const uint4*>(tb1 + dj * 16),
                            *reinterpret_cast<const uint2*>(tb1 + 64 + dj * 8),
                            *reinterpret_cast<const uint2*>(sb + i8p::kSuperGroupHiBytes + dr1 * i8p::kGroupLowBytes + dblk * 8)};
        i8p::codes(b1, q1);
    };
    auto write_sb = [&](unsigned char* sb, const uint32_t (&q0)[8], const uint32_t (&q1)[8]) {
        unsigned char* dst = sb + dkt * (i8p::kSuperRows * BK);
        *reinterpret_cast<uint4*>(dst + sw(dr0, dj * 32)) = make_uint4(q0[0], q0[1], q0[2], q0[3]);
        *reinterpret_cast<uint4*>(dst + sw(dr0, dj * 32 + 16)) = make_uint4(q0[4], q0[5], q0[6], q0[7]);
        *reinterpret_cast<uint4*>(dst + sw(dr0 + 16, dj * 32)) = make_uint4(q1[0], q1[1], q1[2], q1[3]);
        *reinterpret_cast<uint4*>(dst + sw(dr0 + 16, dj * 32 + 16)) = make_uint4(q1[4], q1[5], q1[6], q1[7]);
    };
    int acc[C::MT][C::MR][4] = {}, an = 0;
    for (int kg = 0; kg < i8p::kGroups; ++kg) {
        const int wst = kg & 1;
        mb_wait(w_full + wst, (kg >> 1) & 1u);
        unsigned char* wstage = wt + wst * (C::BR * i8p::kGroup);
        unsigned char* sb0p = wstage;
        unsigned char* sb1p = wstage + (i8p::kSuperGroupHiBytes + i8p::kSuperGroupLowBytes);
        uint32_t q0[8], q1[8];
        read_sb(sb0p, q0, q1);
        consumers_sync<C>();
        write_sb(sb0p, q0, q1);
        read_sb(sb1p, q0, q1);
        consumers_sync<C>();
        write_sb(sb1p, q0, q1);
        consumers_sync<C>();
#pragma unroll
        for (int kt_l = 0; kt_l < i8p::kGroupTiles; ++kt_l, ++an) {
            const int ast = an & 1;
            mb_wait(a_full + ast, (an >> 1) & 1u);
            const unsigned char* as = act + ast * C::BT * BK;
            unsigned af[2][C::MT][4], bf[2][C::MR][2];
            auto load_k = [&](int ks, unsigned (&a)[C::MT][4], unsigned (&b)[C::MR][2]) {
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt)
                    ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * C::WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
                for (int mr = 0; mr < C::MR; mr += 2) {
                    const int r_base = wrw * C::WROW + mr * 8;
                    const unsigned char* wb = wstage + (r_base >> 5) * (i8p::kSuperGroupHiBytes + i8p::kSuperGroupLowBytes) +
                                              kt_l * (i8p::kSuperRows * BK);
                    ldsm4(b[mr][0], b[mr][1], b[mr + 1][0], b[mr + 1][1], su(wb + sw((r_base & 31) + b_row, ks * 32 + b_col)));
                }
            };
            load_k(0, af[0], bf[0]);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int slot = ks & 1;
                if (ks + 1 < 4) load_k(ks + 1, af[slot ^ 1], bf[slot ^ 1]);
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr)
                        mma_s8(acc[mt][mr], af[slot][mt][0], af[slot][mt][1], af[slot][mt][2], af[slot][mt][3],
                               bf[slot][mr][0], bf[slot][mr][1]);
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); __syncwarp();
            if (lane == 0) mb_arrive(a_empty + ast);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); __syncwarp();
        if (lane == 0) mb_arrive(w_empty + wst);
    }
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + wtk * C::WTOK + mt * 16 + gid + h * 8;
            if (tk >= p.ntok) continue;
            const float sa = __ldg(p.a_scale + tk);
#pragma unroll
            for (int mr = 0; mr < C::MR; ++mr) {
                const int r = row0 + wrw * C::WROW + mr * 8 + 2 * tid4;
                if (r >= p.rows) continue;
                const float2 swv = __ldg(reinterpret_cast<const float2*>(p.w_scale + r));
                i8_store2(p.dst, p.ld, tk, r, make_float2(i8_value(acc[mt][mr][2 * h], sa, swv.x), i8_value(acc[mt][mr][2 * h + 1], sa, swv.y)), p.epi);
            }
        }
#else
    (void) p;
#ifdef __CUDA_ARCH__
    if (blockIdx.x == 0 && threadIdx.x == 0)
        printf("i8 gemm planes: TMA/mbarrier kernel requires sm_90 or higher (built for sm_%d)\n", __CUDA_ARCH__ / 10);
#endif
    __trap();
#endif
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
void tmap(TmaDesc* out, const void* base, int64_t rows, int64_t cols, int box_rows) {
    const EncodeFn f = encode_fn();
    CUtensorMap m{};
    const cuuint64_t dim[2] = {(cuuint64_t) cols, (cuuint64_t) rows}, str[1] = {(cuuint64_t) cols};
    const cuuint32_t box[2] = {(cuuint32_t) BK, (cuuint32_t) box_rows}, es[2] = {1, 1};
    if (f == nullptr || f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, str, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "i8 gemm planes: tensor map for a [%lld x %lld] matrix", (long long) rows, (long long) cols);
        std::exit(1);
    }
    std::memcpy(out, &m, sizeof m);
}

template <class C>
void launch_cfg(const Segment& s, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, cudaStream_t stream,
                const float* act_scales, int group) {
    static std::atomic<bool> raised[64];
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) { basalt::log::error("basalt", "i8 gemm planes: device %d out of range", dev); std::exit(1); }
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (major < 9) {
        basalt::log::error("basalt",
                           "i8 gemm planes: unsupported on sm_%d%d (requires Hopper/Blackwell sm_90+ TMA/mbarrier)",
                           major, minor);
        std::exit(1);
    }
    if (!raised[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(gemm_planes_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) {
            basalt::log::error("basalt", "i8 gemm planes: shared-memory opt-in failed"); std::exit(1);
        }
        raised[dev].store(true, std::memory_order_release);
    }
    const int tt = (int) ((tokens + C::BT - 1) / C::BT), rt = (int) ((s.rows + C::BR - 1) / C::BR);
    PlanesArgs p{{}, static_cast<const uint8_t*>(s.w), act_scales ? act_scales : plane_scales(const_cast<void*>(act), tokens, w_cols),
                 s.scales ? s.scales : plane_scales(const_cast<void*>(s.w), s.rows, w_cols),
                 s.dst, s.ld_dst, (int) s.rows, (int) tokens, tt, rt, group < 0 || group > tt ? tt : group, (int) epi};
    tmap(&p.act_tm, act, tokens, w_cols, C::BT);
    gemm_planes_kernel<C><<<(unsigned) (rt * tt), C::NT, C::SMEM, stream>>>(p);
    ck("gemm_planes");
}

}  // namespace

void gemm_planes_dispatch(const Segment& s, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi,
                          cudaStream_t stream, const float* act_scales, int group) {
    namespace i8p = basalt::kernels::i8p;
    if (w_cols != i8p::kIn || s.rows % (2 * i8p::kSuperRows) != 0) {
        basalt::log::error("basalt", "i8 gemm planes: unsupported shape [%lld x %lld]", (long long) s.rows, (long long) w_cols);
        std::exit(1);
    }
    if (tokens <= 32) return launch_cfg<Planes32>(s, w_cols, act, tokens, epi, stream, act_scales, group);
    if (tokens <= 64) return launch_cfg<Planes64>(s, w_cols, act, tokens, epi, stream, act_scales, group);
    launch_cfg<Planes128>(s, w_cols, act, tokens, epi, stream, act_scales, group);
}

}  // namespace basalt::prefill::i8
