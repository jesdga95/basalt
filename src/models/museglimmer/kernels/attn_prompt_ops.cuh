// src/models/museglimmer/kernels/attn_prompt_ops.cuh - PTX/MMA/mbarrier helpers extracted from attn_prompt.cu.
#pragma once

__device__ __forceinline__ unsigned su32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void ldsm4t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_h(unsigned (&c)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float2 halves(unsigned v) { return __half22float2(*reinterpret_cast<const __half2*>(&v)); }
__device__ __forceinline__ unsigned h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float qmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float qsum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ void bar_init(uint64_t* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(su32(b)), "r"(n));
}
__device__ __forceinline__ void bar_expect(uint64_t* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* b, unsigned parity) {
    asm volatile(
        "{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n" ::"r"(su32(b)),
        "r"(parity)
        : "memory");
}
// a box of the map at (c0, c1, c2) into shared memory, its bytes counted on b
__device__ __forceinline__ void tma3(void* dst, const void* map, int c0, int c1, int c2, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3, %4}], [%5];\n" ::"r"(su32(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(su32(b))
                 : "memory");
}
__device__ __forceinline__ void tma2(void* dst, const void* map, int c0, int c1, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3}], [%4];\n" ::"r"(su32(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(su32(b))
                 : "memory");
}

// A tensor map as a kernel argument (as fp4_dense.cu: the bytes at the alignment the hardware needs)
struct alignas(64) MapArg {
    unsigned long long w[16];
};
static_assert(sizeof(MapArg) == sizeof(CUtensorMap), "a map argument is the map's size");

// A tile of kKeys rows of HD halves in shared memory: two [kKeys][64] halves of the columns, each in the 128-byte swizzle
// the tensor copies write (a row's 16-byte pieces in the order of their index xor the row's index mod 8), so the
// ldmatrix reads of 8 rows find 8 different banks.
template <int kKeys> __device__ __forceinline__ int sw(int r, int c) {
    return (c >> 6) * kKeys * 64 + r * 64 + ((((c & 63) >> 3) ^ (r & 7)) << 3) + (c & 7);
}

// Decode one quantized global cache [0..cells-1] into contiguous [cells][n_kv][HD] fp16 cells, producing the exact fp16
// bits that attn_prompt_kernel's inline converter produces.
template <int KF>
__device__ __forceinline__ void stage_kv_to_fp16_body(const uint8_t* __restrict__ k_in, int64_t k_cs,
                                                      const uint8_t* __restrict__ v_in, int64_t v_cs,
                                                      __half* __restrict__ k_out, __half* __restrict__ v_out, int cells,
                                                      int n_kv, int bx, int by, int tx) {
    const int64_t idx = (int64_t) bx * 256 + tx;
    const int g8 = (int) (idx & 15);
    const int64_t ch = idx >> 4;
    if (ch >= (int64_t) cells * n_kv) return;
    const int64_t cell = ch / n_kv;
    const int h = (int) (ch - cell * n_kv);
    const uint8_t* src = (by ? v_in : k_in) + cell * (by ? v_cs : k_cs);
    __half* dst = (by ? v_out : k_out) + ch * HD + 8 * g8;
    uint4 out;
    if constexpr (KF == (int) KvType::F16) {
        out = *reinterpret_cast<const uint4*>(src + h * HD * 2 + 16 * g8);
    } else if constexpr (KF == (int) KvType::N4) {
        constexpr int kRowB = HD / 2;
        const uint32_t codes = *reinterpret_cast<const uint32_t*>(src + h * kRowB + 4 * g8);
        const uint8_t sc = src[n_kv * kRowB + h * (HD / kKvGroup4) + (g8 >> 1)];
        out = kv4_decode8(codes, sc);
    } else if constexpr (KF == (int) KvType::F8) {
        const uint2 w2 = *reinterpret_cast<const uint2*>(src + h * HD + 8 * g8);
        const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
        const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
        const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
        const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
        out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                         *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
    } else {
        const uint2 w2 = *reinterpret_cast<const uint2*>(src + h * HD + 8 * g8);
        const __half* scales = reinterpret_cast<const __half*>(src + n_kv * HD);
        const __half sc = scales[h * (HD / kKvGroup) + (8 * g8) / kKvGroup];
        const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
        const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
        unsigned q[4];
        q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
        q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
        q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
        q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
            q[k] = *reinterpret_cast<const unsigned*>(&v);
        }
        out = make_uint4(q[0], q[1], q[2], q[3]);
    }
    *reinterpret_cast<uint4*>(dst) = out;
}

