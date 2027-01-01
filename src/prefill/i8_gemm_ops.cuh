// src/prefill/i8_gemm_ops.cuh - device PTX/MMA/mbarrier helpers extracted from i8_gemm.cu.
#pragma once

// the stored value of a sum: (float) sum * s_token * s_row, then added to the output (Add)
__device__ __forceinline__ float i8_value(int acc, float sa, float sw) { return __fmul_rn(__fmul_rn((float) acc, sa), sw); }
// two neighbouring outputs (r even) of token tk as the epilogue stores them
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
// a quad's 4 x 4 words transposed: lane q's word j becomes lane j's word q
__device__ __forceinline__ void quad_transpose(unsigned (&w)[4], int q) {
#pragma unroll
    for (int x = 2; x >= 1; x >>= 1)
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            if (a & x) continue;
            const bool hi = (q & x) != 0;
            const unsigned got = __shfl_xor_sync(0xffffffffu, hi ? w[a] : w[a | x], x);
            if (hi) w[a] = got;
            else w[a | x] = got;
        }
}

// The schedule: a BT x BR output tile per CTA, WT x WR warps (warp 0 thread 0 also issues TMA), ST stages.
template <int BT_, int BR_, int WT_, int WR_, int ST_>
struct Cfg {
    static constexpr int BT = BT_, BR = BR_, WT = WT_, WR = WR_, ST = ST_;
    static constexpr int NT = WT * WR * 32;
    static constexpr int WTOK = BT / WT, WROW = BR / WR;
    static constexpr int MT = WTOK / 16, MR = WROW / 8;
    static constexpr int ACT = ST * BT * BK, WGT = ST * BR * BK;
    static constexpr int SCALES = (BT + BR) * 4;   // a tile's token scales, then its row scales
    static constexpr int SMEM = ACT + WGT + (2 * ST + 1) * 8 + SCALES;   // the ring's barriers, then `landed`
    static_assert(WTOK % 16 == 0 && WROW % 8 == 0 && BR <= 256 && BT <= 256 && SMEM <= 99 * 1024);
};
using Big = Cfg<128, 256, 2, 4, 2>;     // NInfer's 128x256x128, warps 2x4, two stages
using Mid = Cfg<128, 128, 4, 2, 2>;     // 128x128x128, warps 4x2
using Small = Cfg<64, 128, 2, 4, 3>;    // 64x128x128, warps 2x4, three stages
using Tiny = Cfg<32, 128, 1, 4, 3>;     // a few dozen tokens (batch windows)

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ unsigned long long l2_evict_first_policy() {
    unsigned long long pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ void st_u4(void* p, uint4 v, bool stream, unsigned long long pol) {
    if (stream) {
        asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                     ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
    } else {
        *reinterpret_cast<uint4*>(p) = v;
    }
}
__device__ __forceinline__ void st_f4(void* p, float4 v, bool stream, unsigned long long pol) {
    if (stream) {
        asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                     ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
    } else {
        *reinterpret_cast<float4*>(p) = v;
    }
}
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
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(su(dst)), "l"(src) : "memory");
}
// the barrier's arrival once every cp.async this thread issued has landed
__device__ __forceinline__ void cp_async_arrive(unsigned long long* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su(b)) : "memory");
}
// the TMA 128-byte swizzle of a [rows][128] tile
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }

