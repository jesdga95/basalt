// src/kernels/cuda/gdn_prompt_ops.cuh - shared constants, structs, and PTX/load helpers for gdn_prompt.cu.
// Included inside gdn_prompt.cu anonymous namespace.
#pragma once

constexpr int S = 128;
// the (key-head, value-head) counts this file runs, and the qkv channels they give
template <int HK, int HV> __host__ __device__ constexpr int conv_channels() { return 2 * HK * S + HV * S; }
constexpr int CK = 16;     // tokens per chunk
constexpr int NTH = 256;   // threads of the prepare kernel
constexpr float kLog2E = 1.4426950408889634f;

// q/k of one key head and chunk; shared by the key head's value heads
struct alignas(256) QkChunk {
    __nv_bfloat16 q[CK * S];
    __nv_bfloat16 k[CK * S];
};
// With G_i = sum_{t<=i} g_t and L_ij = beta_i exp(G_i - G_j) k_i.k_j (j < i):
// solve = (I + L)^-1 diag(beta), mqk_ij = exp(G_i - G_j) q_i.k_j (j <= i), packed directly as BF16 m16n8k16 A-frags.
struct alignas(128) Control {
    uint4 solve[32];    // 512 B: 16x16 BF16 A-fragment (1 uint4 per lane)
    uint4 mqk[32];      // 512 B: 16x16 BF16 A-fragment (1 uint4 per lane)
    float prefix[CK];   //  64 B: exp(G_i)
    float suffix[CK];   //  64 B: exp(G_last - G_i)
};
static_assert(sizeof(QkChunk) == 8192 && sizeof(Control) == 1152, "packet sizes");

__host__ __device__ constexpr int vector_index(int row, int col) { return row * S + (col ^ (row * 8)); }

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float rsqrt_fast(float x) {
    float y;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "r"(__float_as_uint(hi)), "r"(__float_as_uint(lo)));
    return out;
}
__device__ __forceinline__ unsigned movmatrix_t(unsigned pair) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(pair));
    return v;
}
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(bytes)
                 : "memory");
}

// FP32 or BF16 activations (a dense prompt chunk passes BF16 rows, a caller on the FP32 path FP32)
__device__ __forceinline__ float ld1(const float* p) { return *p; }
__device__ __forceinline__ float ld1(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float2 ld2(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 ld2(const __nv_bfloat16* p) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
}
__device__ __forceinline__ float4 ld4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 ld4(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 lo = __bfloat1622float2(b2[0]), hi = __bfloat1622float2(b2[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}
__device__ __forceinline__ float4 ld4_cs(const float* p) { return __ldcs(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ float4 ld4_cs(const __nv_bfloat16* p) {
    const uint2 u = __ldcs(reinterpret_cast<const uint2*>(p));
    const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 lo = __bfloat1622float2(b2[0]), hi = __bfloat1622float2(b2[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}
__device__ __forceinline__ float round_as(float v, const float*) { return v; }
__device__ __forceinline__ float round_as(float v, const __nv_bfloat16*) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

template <class In> struct RawTap4 {
    using type = std::conditional_t<std::is_same_v<In, __nv_bfloat16>, uint2, float4>;
    __device__ __forceinline__ static type load(const In* p) {
        if constexpr (std::is_same_v<In, __nv_bfloat16>) return *reinterpret_cast<const uint2*>(p);
        else return *reinterpret_cast<const float4*>(p);
    }
    __device__ __forceinline__ static float4 unpack(type v) {
        if constexpr (std::is_same_v<In, __nv_bfloat16>) {
            const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            const float2 lo = __bfloat1622float2(b2[0]), hi = __bfloat1622float2(b2[1]);
            return make_float4(lo.x, lo.y, hi.x, hi.y);
        } else {
            return v;
        }
    }
};

// The 4-tap causal conv + SiLU of one channel at token t from its inputs t-3 .. t (the history before the call's first
// token), rounded as the activations are stored: the conv runs inside the kernels that read its output.
template <class In>
__device__ __forceinline__ float conv_silu(float v0, float v1, float v2, float x, const float (&w)[4]) {
    const float s = __fmaf_rn(x, w[3], __fmaf_rn(v2, w[2], __fmaf_rn(v1, w[1], __fmul_rn(v0, w[0]))));
    return round_as(__fdividef(s, 1.0f + __expf(-s)), (const In*) nullptr);
}

template <int G> struct PrepareShared {
    union {
        QkChunk qk;
        float solve_f[G][CK * CK];   // reuses qk after qk has been streamed to global memory
    } u;
    Control control[G];
    float gram[2][CK * CK];          // K K^T and Q K^T before the decays
    float prefix[G][CK];
    float inv_prefix[G][CK];
    float beta[G][CK];
    float lower[G][CK * CK];
    int fast_mul[G];
};
