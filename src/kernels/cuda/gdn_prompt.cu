// src/kernels/cuda/gdn_prompt.cu - the prompt path's GDN (include/basalt/kernels/gdn_prompt.hpp): gates, conv, and the
// gated delta rule in chunks of 16 tokens on the tensor cores.
// Per chunk and key head, gdn_prepare_kernel convolves q/k and builds the L2-normalized BF16 q/k packet, and per value
// head the within-chunk BF16 solve (I + L)^-1 diag(beta), the BF16 decayed q.k products and the cumulative decays;
// gdn_chunk_kernel then convolves the values and carries the FP32 state across the chunks: prediction K S and history
// Q S (BF16 MMA), the residual through the BF16 solve, the output, and S = decay S + K^T diag(suffix) Delta.
// Adapted from Infernix (Ian Ranson and contributors), src/ops/linear_attention/gated_delta_net/chunked/,
// Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/i8_rows.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace basalt::kernels {
namespace {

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

// Block (chunk, key head): warps 0..3 convolve and L2-normalize Q (4 rows/warp, 4 contiguous cols/lane), warps 4..7 do
// K, then build the Gram products once per key head and the BF16 control packet of each value head (qh, qh + HK, ...).
template <class In, int HK, int HV>
__global__ void __launch_bounds__(NTH, 4) gdn_prepare_kernel(const float* __restrict__ hist, const In* __restrict__ qkv,
                                                             const float* __restrict__ conv_w,
                                                             const float* __restrict__ gate,
                                                             const float* __restrict__ beta, float eps, int t0,
                                                             int slice_T, QkChunk* __restrict__ qk_out,
                                                             Control* __restrict__ ctl_out) {
    constexpr int C = conv_channels<HK, HV>(), G = HV / HK;
    static_assert(CK * G <= 64, "gdn_prepare_kernel warp phases assume at most 64 decay lanes");
    __shared__ PrepareShared<G> sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qh = blockIdx.x % HK, chunk = blockIdx.x / HK;
    const int start = t0 + chunk * CK, length = min(CK, t0 + slice_T - start);
    {
        const bool is_k = warp >= 4;
        const int r0 = (warp & 3) * 4;
        const int col0 = lane * 4;
        const int ch0 = (is_k ? HK * S : 0) + qh * S + col0;
        float w[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 wv = *reinterpret_cast<const float4*>(conv_w + (ch0 + i) * 4);
            w[i][0] = wv.x; w[i][1] = wv.y; w[i][2] = wv.z; w[i][3] = wv.w;
        }
        auto tap4 = [&](int t) -> float4 {
            if (t >= 0) return ld4(qkv + (int64_t) t * C + ch0);
            const int h = t + 3;
            return make_float4(hist[(ch0 + 0) * 3 + h], hist[(ch0 + 1) * 3 + h], hist[(ch0 + 2) * 3 + h],
                               hist[(ch0 + 3) * 3 + h]);
        };
        using T4 = typename RawTap4<In>::type;
        float4 x0{}, x1{}, x2{};
        T4 raw[4];
        if (r0 < length) {
            x0 = tap4(start + r0 - 3);
            x1 = tap4(start + r0 - 2);
            x2 = tap4(start + r0 - 1);
#pragma unroll
            for (int rr = 0; rr < 4; ++rr)
                if (r0 + rr < length) raw[rr] = RawTap4<In>::load(qkv + (int64_t) (start + r0 + rr) * C + ch0);
        }
        __nv_bfloat16* dst = is_k ? sm.u.qk.k : sm.u.qk.q;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = r0 + rr;
            uint2 pk = make_uint2(0, 0);
            if (r < length) {
                const float4 x = RawTap4<In>::unpack(raw[rr]);
                const float y0 = conv_silu<In>(x0.x, x1.x, x2.x, x.x, w[0]);
                const float y1 = conv_silu<In>(x0.y, x1.y, x2.y, x.y, w[1]);
                const float y2 = conv_silu<In>(x0.z, x1.z, x2.z, x.z, w[2]);
                const float y3 = conv_silu<In>(x0.w, x1.w, x2.w, x.w, w[3]);
                x0 = x1; x1 = x2; x2 = x;
                float sq = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
                const float inv = rsqrt_fast(sq + eps);
                pk = make_uint2(pack_bf16x2(y0 * inv, y1 * inv), pack_bf16x2(y2 * inv, y3 * inv));
            }
            *reinterpret_cast<uint2*>(dst + vector_index(r, col0)) = pk;
        }
    }
    __syncthreads();
    // Run three independent phases concurrently after sm.u.qk is ready:
    //   warps 0..1: K K^T and Q K^T into sm.gram
    //   warps 2..3 (first CK*G lanes): gate/beta loads and cumulative decays
    //   warps 4..7: stream sm.u.qk to qk_out
    const int chunks = (slice_T + CK - 1) / CK;
    if (tid < 64) {
        const __nv_bfloat16* a = tid < 32 ? sm.u.qk.k : sm.u.qk.q;
        float acc[2][4] = {};
#pragma unroll
        for (int off = 0; off < S; off += 16) {
            unsigned af[4];
            ldsm_x4(af[0], af[1], af[2], af[3],
                    smem_addr(a + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, off + (lane >> 4) * 8)));
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                unsigned b[2];
                ldsm_x2(b[0], b[1],
                        smem_addr(sm.u.qk.k + vector_index(n * 8 + (lane & 7), off + ((lane >> 3) & 1) * 8)));
                mma_bf16(acc[n], af[0], af[1], af[2], af[3], b[0], b[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = lane / 4 + (i / 2) * 8, c = n * 8 + (lane & 3) * 2 + (i & 1);
                sm.gram[warp][r * CK + c] = acc[n][i];
            }
    } else if (tid < 64 + CK * G) {
        const int dtid = tid - 64, dwarp = dtid >> 5;
        const int j = dtid / CK, i = dtid % CK, head = qh + j * HK;
        const int live = min(32, CK * G - 32 * dwarp);
        const unsigned mask = live == 32 ? 0xffffffffu : (1u << live) - 1u;
        const int64_t off = (int64_t) (start + i) * HV + head;
        float g = i < length ? gate[off] : 0.0f;
        sm.beta[j][i] = i < length ? beta[off] : 0.0f;
#pragma unroll
        for (int o = 1; o < CK; o <<= 1) {
            const float prev = __shfl_up_sync(mask, g, o, CK);
            if (i >= o) g += prev;
        }
        sm.prefix[j][i] = g;
        const float p0 = ex2(g * kLog2E);
        sm.control[j].prefix[i] = p0;
        sm.inv_prefix[j][i] = (p0 > 0.0f) ? __fdividef(1.0f, p0) : 0.0f;
        const float last = __shfl_sync(mask, g, CK - 1, CK);
        sm.control[j].suffix[i] = ex2((last - g) * kLog2E);
        if (i == CK - 1) sm.fast_mul[j] = (g > -80.0f) ? 1 : 0;
    } else if (tid >= 128) {
        uint4* qd = reinterpret_cast<uint4*>(qk_out + (int64_t) qh * chunks + chunk);
        const uint4* qs4 = reinterpret_cast<const uint4*>(&sm.u.qk);
#pragma unroll
        for (int i = tid - 128; i < (int) (sizeof(QkChunk) / 16); i += 128) qd[i] = qs4[i];
    }
    __syncthreads();
    // Warps 0..3 build strictly-lower L; warps 4..4+G-1 pack BF16 mqk A-frags concurrently.
    if (tid < 128) {
        for (int e = tid; e < G * CK * CK; e += 128) {
            const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
            float v_l = 0.0f;
            if (r > c) {
                const float decay = sm.fast_mul[j] ? (sm.control[j].prefix[r] * sm.inv_prefix[j][c])
                                                   : ex2((sm.prefix[j][r] - sm.prefix[j][c]) * kLog2E);
                v_l = sm.beta[j][r] * sm.gram[0][r * CK + c] * decay;
            }
            sm.lower[j][r * CK + c] = v_l;
        }
    } else if (tid < 128 + G * 32) {
        const int j = (tid - 128) >> 5;
        const int g = lane >> 2, t4 = lane & 3;
        const int r0 = g, r1 = g + 8, c00 = 2 * t4, c01 = c00 + 1, c10 = 8 + c00, c11 = c10 + 1;
        const bool fm = sm.fast_mul[j] != 0;
        auto eval_m = [&](int r, int c) -> float {
            if (r < c) return 0.0f;
            const float d = fm ? (sm.control[j].prefix[r] * sm.inv_prefix[j][c])
                               : ex2((sm.prefix[j][r] - sm.prefix[j][c]) * kLog2E);
            return sm.gram[1][r * CK + c] * d;
        };
        sm.control[j].mqk[lane] = make_uint4(
            pack_bf16x2(eval_m(r0, c00), eval_m(r0, c01)), pack_bf16x2(eval_m(r1, c00), eval_m(r1, c01)),
            pack_bf16x2(eval_m(r0, c10), eval_m(r0, c11)), pack_bf16x2(eval_m(r1, c10), eval_m(r1, c11)));
    }
    __syncthreads();
    // Warps 0..1 solve (I + L)^-1 diag(beta) into sm.u.solve_f (reusing dead qk) while warps 2..7 stream the
    // already-finished mqk/prefix/suffix tail of Control to ctl_out.
    constexpr int CW = (int) (sizeof(Control) / 16);
    constexpr int SW = 32;   // sizeof(solve) / 16
    constexpr int TW = CW - SW;
    if (tid < G * CK) {
        const int head = tid / CK, c = tid % CK;
        const float* lower = sm.lower[head];
        const float scale = sm.beta[head][c];
        float column[CK];
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            float val = r == c ? 1.0f : 0.0f;
#pragma unroll
            for (int k = 0; k < r; ++k) val = fmaf(-lower[r * CK + k], column[k], val);
            column[r] = val;
            sm.u.solve_f[head][r * CK + c] = val * scale;
        }
    } else if (tid >= 64) {
        for (int e = tid - 64; e < G * TW; e += NTH - 64) {
            const int j = e / TW, w = SW + (e % TW);
            reinterpret_cast<uint4*>(ctl_out + (int64_t) (qh + j * HK) * chunks + chunk)[w] =
                reinterpret_cast<const uint4*>(&sm.control[j])[w];
        }
    }
    __syncthreads();
    if (tid < G * 32) {
        const int j = tid >> 5;
        const int g = lane >> 2, t4 = lane & 3;
        const int r0 = g, r1 = g + 8, c00 = 2 * t4, c01 = c00 + 1, c10 = 8 + c00, c11 = c10 + 1;
        const float* sf = sm.u.solve_f[j];
        (ctl_out + (int64_t) (qh + j * HK) * chunks + chunk)->solve[lane] = make_uint4(
            pack_bf16x2(sf[r0 * CK + c00], sf[r0 * CK + c01]), pack_bf16x2(sf[r1 * CK + c00], sf[r1 * CK + c01]),
            pack_bf16x2(sf[r0 * CK + c10], sf[r0 * CK + c11]), pack_bf16x2(sf[r1 * CK + c10], sf[r1 * CK + c11]));
    }
}

// ---------------------------------------------------------------- the recurrence
// Block (value head, DV-column stripe): DV / 8 consumer warps, warp w owning value columns 8 w .. 8 w + 7 of the
// stripe and all 128 key rows of the state in its MMA accumulators, and one producer warp that streams the chunks
// through a ring of stages (the q/k and BF16 control packets by cp.async, the values through the conv).  A consumer
// never waits on another: the state and 16 x 16 products transpose via movmatrix in registers, so a chunk has no block
// barrier.  Pipeline, warp-local state and stripe cost model adapted from ninfer (Neroued and contributors),
// src/ops/linear_attention/gated_delta_net/recurrence/rtx5090/chunk_recurrence.cuh and recurrence/rtx5090/plan.cpp,
// Apache-2.0: see THIRD_PARTY_LICENSES.
struct alignas(16) QkTile {
    __nv_bfloat16 q[CK * S];
    __nv_bfloat16 k[CK * S];
};
struct alignas(16) ControlTile {
    uint4 solve[32];
    uint4 mqk[32];
    float prefix[CK];
    float suffix[CK];
};
static_assert(sizeof(QkTile) == sizeof(QkChunk) && sizeof(ControlTile) == sizeof(Control), "tile sizes");
template <class In, int DV> struct alignas(16) Stage {
    QkTile qk;
    ControlTile control;
    In value[CK * DV];   // the stripe's conv inputs, [token][column] swizzled by value_index
};
template <class In, int HV, int DV> struct ChunkShared {
    // With BF16 ControlTile (1152 B), a DV=32 BF16 stage is 10,368 B:
    //   - ST=3 (30.4 KiB) lets 3 blocks reside per SM on 99 KiB SMs, so HV=32 (128 blocks) runs in 1 wave
    //     on 48-SM cards while keeping a 3-stage async ring across Blackwell GPUs.
    //   - ST=2 (20.3 KiB) lets 4 blocks reside per SM for HV=48 (192 blocks -> 1 wave on 48 SMs, 3/SM on 64-95 SMs).
    static constexpr int ST = (DV == 32 && sizeof(In) == 2) ? (HV == 48 ? 2 : 3) : 4;
    Stage<In, DV> stage[ST];
    uint64_t full[ST], empty[ST];
};
// a warp's float2 reads of 8 rows x its 8 columns spread over the banks
template <int DV> __device__ __forceinline__ int value_index(int row, int col) {
    if constexpr (DV >= 32) return row * DV + (col ^ ((row & 3) * 8));
    else if constexpr (DV == 16) return row * DV + (col ^ (((row >> 1) & 1) * 8));
    else return row * DV + col;
}

__device__ __forceinline__ void mbar_init(uint64_t* b, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, unsigned parity) {
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
                 "@!done bra wait_%=;\n"
                 "}" ::"r"(smem_addr(b)),
                 "r"(parity)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cp_async(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_addr(b)) : "memory");
}

__device__ __forceinline__ void load_bf16_a(const __nv_bfloat16* p, int k, int lane, unsigned (&a)[4]) {
    ldsm_x4(a[0], a[1], a[2], a[3], smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8)));
}
__device__ __forceinline__ void load_bf16_at(const __nv_bfloat16* p, int key, int lane, unsigned (&a)[4]) {
    ldsm_x4_t(a[0], a[1], a[2], a[3],
              smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8)));
}
// acc += M[16 x 16] x X[16 x 8] on BF16 tensor cores, X in accumulator layout and M pre-packed as BF16 A-frag.
__device__ __forceinline__ void matrix_x_bf16(float (&acc)[4], const uint4* m, const float (&x)[4], int lane) {
    const unsigned b0 = movmatrix_t(pack_bf16x2(x[0], x[1]));
    const unsigned b1 = movmatrix_t(pack_bf16x2(x[2], x[3]));
    const uint4 a = m[lane];
    mma_bf16(acc, a.x, a.y, a.z, a.w, b0, b1);
}

// The producer only copies: the q/k and control packets and the stripe's raw value rows (zero past T).
template <class In, int HK, int HV, int DV>
__device__ __forceinline__ void produce(ChunkShared<In, HV, DV>& sm, const In* __restrict__ qkv,
                                        const QkChunk* __restrict__ qk, const Control* __restrict__ ctl, int head,
                                        int vstart, int chunks, int t0, int slice_T, int lane) {
    constexpr int C = conv_channels<HK, HV>();
    constexpr int PER_ROW = DV * (int) sizeof(In) / 16, EL = 16 / (int) sizeof(In);
    constexpr int ST = ChunkShared<In, HV, DV>::ST;
    const QkChunk* qsrc = qk + (int64_t) (head % HK) * chunks;
    const Control* csrc = ctl + (int64_t) head * chunks;
    const In* vsrc = qkv + 2 * HK * S + head * S + vstart;
    const int t_end = t0 + slice_T;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        if (chunk >= ST) mbar_wait(&sm.empty[slot], ((chunk / ST) - 1) & 1);
        Stage<In, DV>& st = sm.stage[slot];
        const uint4* qs = reinterpret_cast<const uint4*>(qsrc + chunk);
        uint4* qd = reinterpret_cast<uint4*>(&st.qk);
#pragma unroll
        for (int i = lane; i < (int) (sizeof(QkTile) / 16); i += 32) cp16(qd + i, qs + i, 16);
        const uint4* cs = reinterpret_cast<const uint4*>(csrc + chunk);
        uint4* cd = reinterpret_cast<uint4*>(&st.control);
#pragma unroll
        for (int i = lane; i < (int) (sizeof(ControlTile) / 16); i += 32) cp16(cd + i, cs + i, 16);
#pragma unroll
        for (int i = lane; i < CK * PER_ROW; i += 32) {
            const int row = i / PER_ROW, col = (i % PER_ROW) * EL, t = t0 + chunk * CK + row;
            cp16(st.value + value_index<DV>(row, col), vsrc + (int64_t) (t < t_end ? t : 0) * C + col,
                 t < t_end ? 16 : 0);
        }
        mbar_arrive_cp_async(&sm.full[slot]);
    }
}

// The consumers convolve their own values: lane (g, t) the rows g and g + 8 of its columns 2t, 2t + 1, from the rows
// g - 3 .. g and g + 5 .. g + 8; the rows before the chunk are the previous chunk's 13 .. 15 (lanes g = 5 .. 7 keep
// their row g + 8), or the history before the first.
template <class In, int HK, int HV, int DV>
__device__ __forceinline__ void consume(ChunkShared<In, HV, DV>& sm, float* __restrict__ state,
                                        const float* __restrict__ hist, const In* __restrict__ qkv,
                                        const float* __restrict__ conv_w, __nv_bfloat16* __restrict__ y, int head,
                                        int vstart, int chunks, int t0, int slice_T, int warp, int lane) {
    constexpr int C = conv_channels<HK, HV>();
    constexpr int ST = ChunkShared<In, HV, DV>::ST;
    constexpr int MT = S / 16;   // key tiles
    const int g = lane / 4, t = lane & 3;
    const size_t rs = (size_t) HV * S;   // state row stride: state[key][value head][value]
    const float scale = rsqrtf((float) S);
    const int col = warp * 8 + t * 2;
    float st[MT][4];   // S[key][value] tiles as MMA accumulators
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int key = m * 16 + g, v = head * S + vstart + col;
        const float2 a = *reinterpret_cast<const float2*>(state + key * rs + v);
        const float2 b = *reinterpret_cast<const float2*>(state + (key + 8) * rs + v);
        st[m][0] = a.x; st[m][1] = a.y; st[m][2] = b.x; st[m][3] = b.y;
    }
    const int ch = 2 * HK * S + head * S + vstart + col;
    float w0[4], w1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { w0[i] = conv_w[ch * 4 + i]; w1[i] = conv_w[(ch + 1) * 4 + i]; }
    float2 last = make_float2(0.0f, 0.0f);
    if (g >= 5) {
        if (t0 > 0) last = ld2(qkv + (int64_t) (t0 + g - 8) * C + ch);
        else last = make_float2(hist[ch * 3 + g - 5], hist[(ch + 1) * 3 + g - 5]);
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        float2 prev[3];
#pragma unroll
        for (int i = 0; i < 3; ++i)
            prev[i] = make_float2(__shfl_sync(0xffffffffu, last.x, (5 + i) * 4 + t),
                                  __shfl_sync(0xffffffffu, last.y, (5 + i) * 4 + t));
        mbar_wait(&sm.full[slot], (chunk / ST) & 1);
        const Stage<In, DV>& sg = sm.stage[slot];
        const ControlTile& p = sg.control;
        float hist_acc[4] = {}, pred[4] = {};
        // pred = K S and hist = Q S (BF16 MMA, the state rounded to BF16 as their shared B operand)
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            unsigned ka[4], qa[4];
            load_bf16_a(sg.qk.k, m * 16, lane, ka);
            load_bf16_a(sg.qk.q, m * 16, lane, qa);
            const unsigned b0 = movmatrix_t(pack_bf16x2(st[m][0], st[m][1]));
            const unsigned b1 = movmatrix_t(pack_bf16x2(st[m][2], st[m][3]));
            mma_bf16(pred, ka[0], ka[1], ka[2], ka[3], b0, b1);
            mma_bf16(hist_acc, qa[0], qa[1], qa[2], qa[3], b0, b1);
        }
        // the values: the conv of rows g and g + 8
        float2 x[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = g - 3 + i;
            x[i] = row >= 0 ? ld2(sg.value + value_index<DV>(row, col)) : row == -3 ? prev[0] : row == -2 ? prev[1] : prev[2];
            x[4 + i] = ld2(sg.value + value_index<DV>(g + 5 + i, col));
        }
        last = x[7];
        const bool live0 = chunk * CK + g < slice_T, live1 = chunk * CK + g + 8 < slice_T;
        const float v00 = live0 ? conv_silu<In>(x[0].x, x[1].x, x[2].x, x[3].x, w0) : 0.0f;
        const float v01 = live0 ? conv_silu<In>(x[0].y, x[1].y, x[2].y, x[3].y, w1) : 0.0f;
        const float v10 = live1 ? conv_silu<In>(x[4].x, x[5].x, x[6].x, x[7].x, w0) : 0.0f;
        const float v11 = live1 ? conv_silu<In>(x[4].y, x[5].y, x[6].y, x[7].y, w1) : 0.0f;
        // residual R = V - diag(prefix) K S
        const float r[4] = {v00 - p.prefix[g] * pred[0], v01 - p.prefix[g] * pred[1],
                            v10 - p.prefix[g + 8] * pred[2], v11 - p.prefix[g + 8] * pred[3]};
        // Delta = solve R (BF16 MMA)
        float d[4] = {};
        matrix_x_bf16(d, p.solve, r, lane);
        // out = diag(prefix) Q S + mqk Delta (BF16 MMA)
        hist_acc[0] *= p.prefix[g]; hist_acc[1] *= p.prefix[g];
        hist_acc[2] *= p.prefix[g + 8]; hist_acc[3] *= p.prefix[g + 8];
        matrix_x_bf16(hist_acc, p.mqk, d, lane);
        {
            const int t_rel = chunk * CK + g;
            __nv_bfloat16* o = y + ((int64_t) t_rel * HV + head) * S + vstart + col;
            if (live0)
                *reinterpret_cast<__nv_bfloat162*>(o) = __floats2bfloat162_rn(hist_acc[0] * scale, hist_acc[1] * scale);
            if (live1)
                *reinterpret_cast<__nv_bfloat162*>(o + (int64_t) 8 * HV * S) =
                    __floats2bfloat162_rn(hist_acc[2] * scale, hist_acc[3] * scale);
        }
        // S = decay S + K^T diag(suffix) Delta; the state stays FP32, Delta goes to BF16 for this product only
        const unsigned db0 = movmatrix_t(pack_bf16x2(d[0] * p.suffix[g], d[1] * p.suffix[g]));
        const unsigned db1 = movmatrix_t(pack_bf16x2(d[2] * p.suffix[g + 8], d[3] * p.suffix[g + 8]));
        const float decay = p.prefix[CK - 1];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            st[m][0] *= decay; st[m][1] *= decay; st[m][2] *= decay; st[m][3] *= decay;
            unsigned af[4];
            load_bf16_at(sg.qk.k, m * 16, lane, af);
            mma_bf16(st[m], af[0], af[1], af[2], af[3], db0, db1);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[slot]);
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int key = m * 16 + g, v = head * S + vstart + col;
        *reinterpret_cast<float2*>(state + key * rs + v) = make_float2(st[m][0], st[m][1]);
        *reinterpret_cast<float2*>(state + (key + 8) * rs + v) = make_float2(st[m][2], st[m][3]);
    }
}

template <class In, int HK, int HV, int DV>
__global__ void __launch_bounds__((DV / 8 + 1) * 32) gdn_chunk_kernel(
    float* __restrict__ state, const float* __restrict__ hist, const In* __restrict__ qkv,
    const float* __restrict__ conv_w, const QkChunk* __restrict__ qk, const Control* __restrict__ ctl,
    __nv_bfloat16* __restrict__ y, int t0, int slice_T) {
    constexpr int ST = ChunkShared<In, HV, DV>::ST;
    constexpr int NC = DV / 8;   // consumer warps
    extern __shared__ __align__(16) unsigned char backing[];
    auto& sm = *reinterpret_cast<ChunkShared<In, HV, DV>*>(backing);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.x / (S / DV), vstart = (blockIdx.x % (S / DV)) * DV;
    const int chunks = (slice_T + CK - 1) / CK;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < ST; ++i) {
            mbar_init(&sm.full[i], 32);   // the producer's cp.async arrivals
            mbar_init(&sm.empty[i], NC);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == NC) produce<In, HK, HV, DV>(sm, qkv, qk, ctl, head, vstart, chunks, t0, slice_T, lane);
    else consume<In, HK, HV, DV>(sm, state, hist, qkv, conv_w, y, head, vstart, chunks, t0, slice_T, warp, lane);
}

__device__ __forceinline__ float sigm(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }

// Vectorized output norm rmsnorm(o) * gamma * act(z) over each head's 128 columns (4 contiguous elements per lane),
// streaming z and codes with L2 evict-first hints so the L2-resident y slice and state stay hot.
enum class NormOut { E4M3, I8, Bf16, Half };
constexpr int kNormWarps = 16;
template <class In, NormOut Out, int HV>
__global__ void __launch_bounds__(kNormWarps * 32, 2) gdn_out_norm_token_kernel(
    const In* __restrict__ z, const float* __restrict__ gamma, float eps, const __nv_bfloat16* __restrict__ y,
    uint8_t* __restrict__ codes, float* __restrict__ scales, __nv_bfloat16* __restrict__ yn16,
    float* __restrict__ rowmax, uint16_t* __restrict__ y16, float* __restrict__ yn, GdnGate act,
    float* __restrict__ amax_out = nullptr, const float* __restrict__ amax_in = nullptr) {
    constexpr bool Keep = Out == NormOut::E4M3 || Out == NormOut::I8;
    __shared__ float red[kNormWarps];
    constexpr int kNormHeads = (HV + kNormWarps - 1) / kNormWarps;
    const int64_t t = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, col0 = lane * 4;
    const float4 gm = *reinterpret_cast<const float4*>(gamma + col0);
    const float g[4] = {gm.x, gm.y, gm.z, gm.w};
    float v[kNormHeads][4];
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < kNormHeads; ++i) {
        const int head = warp + i * kNormWarps;
        if (head >= HV) break;
        const size_t base = (size_t) t * HV * S + (size_t) head * S;
        const float4 yv = ld4(y + base + col0);
        const float4 zv4 = ld4_cs(z + base + col0);
        float oc[4] = {yv.x, yv.y, yv.z, yv.w};
        const float zv[4] = {zv4.x, zv4.y, zv4.z, zv4.w};
        float ss = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] + oc[3] * oc[3];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = rsqrtf(ss / (float) S + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            oc[k] = oc[k] * inv * g[k] * (act == GdnGate::Silu ? zv[k] * sigm(zv[k]) : sigm(zv[k]));
        if constexpr (Out == NormOut::Half) {
            if (y16) {
                uint16_t h[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float f = oc[k];
                    if constexpr (std::is_same_v<In, __nv_bfloat16>) {
                        f = __bfloat162float(__float2bfloat16_rn(oc[k]));
                        if (!isnan(f)) f = fminf(fmaxf(f, -65504.0f), 65504.0f);
                    }
                    h[k] = __half_as_ushort(__float2half_rn(f));
                }
                *reinterpret_cast<uint2*>(y16 + base + col0) = *reinterpret_cast<const uint2*>(h);
            }
            if (yn) *reinterpret_cast<float4*>(yn + base + col0) = make_float4(oc[0], oc[1], oc[2], oc[3]);
        } else if constexpr (Keep) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                v[i][k] = Out == NormOut::I8 ? prefill::i8::round_f16(oc[k]) : oc[k];
                m = fmaxf(m, fabsf(v[i][k]));
            }
        } else {
            __nv_bfloat16 b[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                b[k] = __float2bfloat16_rn(oc[k]);
                m = fmaxf(m, fabsf(__bfloat162float(b[k])));
            }
            *reinterpret_cast<uint2*>(yn16 + base + col0) = *reinterpret_cast<const uint2*>(b);
        }
    }
    if constexpr (Out != NormOut::Half) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) red[warp] = m;
        __syncthreads();
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < kNormWarps; ++i) amax = fmaxf(amax, red[i]);
        if (amax_out != nullptr) {   // the TP pass: this rank's amax only
            if (threadIdx.x == 0) amax_out[t] = amax;
            return;
        }
        if (amax_in != nullptr) amax = fmaxf(amax_in[t], amax_in[gridDim.x + t]);   // both ranks' heads: the full row's
        if constexpr (Out == NormOut::I8) {
            if (threadIdx.x == 0) scales[t] = prefill::i8::row_scale(amax);
            const float q = prefill::i8::row_inv(amax);
#pragma unroll
            for (int i = 0; i < kNormHeads; ++i) {
                const int head = warp + i * kNormWarps;
                if (head >= HV) break;
                int8_t b[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) b[k] = prefill::i8::code(v[i][k], q);
                __stcs(reinterpret_cast<uint32_t*>(codes + (size_t) t * HV * S + (size_t) head * S + col0),
                       *reinterpret_cast<const uint32_t*>(b));
            }
        } else if constexpr (Out == NormOut::E4M3) {
            if (threadIdx.x == 0) scales[t] = amax / 448.0f;
            const float q = amax > 0.0f ? 448.0f / amax : 0.0f;
#pragma unroll
            for (int i = 0; i < kNormHeads; ++i) {
                const int head = warp + i * kNormWarps;
                if (head >= HV) break;
                uint8_t b[4];
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    b[k] = (uint8_t) __nv_cvt_float_to_fp8(v[i][k] * q, __NV_SATFINITE, __NV_E4M3);
                __stcs(reinterpret_cast<uint32_t*>(codes + (size_t) t * HV * S + (size_t) head * S + col0),
                       *reinterpret_cast<const uint32_t*>(b));
            }
        } else {
            if (threadIdx.x == 0 && rowmax) rowmax[t] = amax;
        }
    }
}

// ---------------------------------------------------------------- gates and conv
template <int HV>
__global__ void gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt,
                                 const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta,
                                 int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV, h = i % HV;
    const float v = ab[t * 2 * HV + h] + dt[h];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta[i] = __fdividef(1.0f, 1.0f + __expf(-ab[t * 2 * HV + HV + h]));
}
// the history after the chunk: its last three inputs (the older history where the chunk is shorter than 3)
template <class In, int HK, int HV>
__global__ void gdn_conv_hist_kernel(float* __restrict__ hist, const In* __restrict__ qkv, int64_t T) {
    constexpr int C = conv_channels<HK, HV>();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? ld1(qkv + t * C + c) : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

// The recurrence's stripe width: the fewest estimated nanoseconds over the chunks.  Per width the blocks an SM holds
// (shared memory) and the time per 16-token chunk with one block on an SM and with two (they compete), measured on
// the 5090; blocks past what the SMs hold run in further waves.  The model is ninfer's (recurrence/rtx5090/plan.cpp).
struct StripeCost {
    int width, resident;
    double one_ns, full_ns;
};
constexpr StripeCost kStripes[] = {{8, 2, 463, 621}, {16, 2, 486, 812}, {32, 2, 530, 912}, {64, 1, 884, 884}};
int pick_stripe(int v_heads, int sms, bool bf16) {
    if (bf16 && v_heads == 32 && v_heads * (S / 64) <= sms && sms < v_heads * (S / 32)) return 64;
    int best = 64;
    double lowest = 1e300;
    for (const StripeCost& c : kStripes) {
        const int64_t blocks = (int64_t) v_heads * (S / c.width), capacity = (int64_t) sms * c.resident;
        const int64_t waves = blocks / capacity, rest = blocks % capacity;
        double ns = (double) waves * c.full_ns;
        if (rest) {
            ns += c.one_ns;
            if (rest > sms) ns += (double) (rest - sms) / sms * (c.full_ns - c.one_ns);
        }
        if (ns < lowest) { lowest = ns; best = c.width; }
    }
    return best;
}

// the shared-memory opt-in is per device (a layer split runs this on several, from different threads)
template <class In, int HK, int HV, int DV>
void launch_chunk(float* state, const float* hist, const In* qkv, const float* conv_w, const QkChunk* qk,
                  const Control* ctl, __nv_bfloat16* y, int t0, int slice_T, int dev, cudaStream_t s) {
    static std::atomic<bool> attr[64];
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(gdn_chunk_kernel<In, HK, HV, DV>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(ChunkShared<In, HV, DV>)) != cudaSuccess) {
            basalt::log::error("basalt", "gdn_recurrence: shared-memory opt-in failed");
            std::abort();
        }
        attr[dev].store(true, std::memory_order_release);
    }
    gdn_chunk_kernel<In, HK, HV, DV><<<HV * (S / DV), (DV / 8 + 1) * 32, sizeof(ChunkShared<In, HV, DV>), s>>>(
        state, hist, qkv, conv_w, qk, ctl, y, t0, slice_T);
}

}  // namespace

bool gdn_prompt_supported(int state, int k_heads, int v_heads, int conv_taps) {
    return state == S &&
           ((k_heads == 16 && (v_heads == 48 || v_heads == 32 || v_heads == 64)) || (k_heads == 8 && v_heads == 16)) &&
           conv_taps == 4;
}

template <int HV>
void gates_impl(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T,
                void* stream) {
    if (T > 0)
        gdn_gates_kernel<HV><<<(unsigned) ((T * HV + 255) / 256), 256, 0, (cudaStream_t) stream>>>(ab, dt, ssm_a, gate,
                                                                                                   beta, T);
    check("gdn_gates");
}
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream,
               int v_heads) {
    if (v_heads == 16) gates_impl<16>(ab, dt, ssm_a, gate, beta, T, stream);
    else if (v_heads == 32) gates_impl<32>(ab, dt, ssm_a, gate, beta, T, stream);
    else if (v_heads == 64) gates_impl<64>(ab, dt, ssm_a, gate, beta, T, stream);
    else gates_impl<48>(ab, dt, ssm_a, gate, beta, T, stream);
}

constexpr int64_t kMaxSliceChunks = 128;

uint64_t gdn_work_bytes(int64_t T, int v_heads) {
    int64_t chunks = (T + CK - 1) / CK;
    if (chunks > kMaxSliceChunks) chunks = kMaxSliceChunks;
    const uint64_t kh = (v_heads == 16) ? 8u : 16u;
    return (uint64_t) chunks * (kh * sizeof(QkChunk) + (uint64_t) v_heads * sizeof(Control));
}

thread_local const GdnRowAmaxHook* g_amax_hook = nullptr;
void gdn_row_amax_hook(const GdnRowAmaxHook* h) { g_amax_hook = h; }

namespace {
template <class In, int HK, int HV>
void recurrence_impl(float* state, float* history, const In* qkv, const float* conv_w, const float* gate,
                     const float* beta, const In* z, const float* gamma, float eps, void* work, __nv_bfloat16* y,
                     uint16_t* y16, int64_t T, void* stream, GdnGate act, float* yn, uint8_t* y8, float* y8_scale,
                     uint16_t* yn16 = nullptr, float* rowmax = nullptr, int8_t* yq = nullptr,
                     float* yq_scale = nullptr) {
    if (T > 0) {
        constexpr int C = conv_channels<HK, HV>();
        constexpr unsigned NT = kNormWarps * 32;
        const cudaStream_t s = (cudaStream_t) stream;
        static std::atomic<int> sms[64];
        static std::atomic<int> l2_bytes[64];
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev < 0 || dev >= 64) { basalt::log::error("basalt", "gdn_recurrence: device %d out of range", dev); std::abort(); }
        // `sms` is published last: a thread that sees it also sees the L2 size, whose 0 means a discrete GPU.
        int n = sms[dev].load(std::memory_order_acquire);
        int l2 = l2_bytes[dev].load(std::memory_order_relaxed);
        if (!n) {
            cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
            int integrated = 0;
            cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
            if (integrated) cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
            l2_bytes[dev].store(l2, std::memory_order_relaxed);
            sms[dev].store(n, std::memory_order_release);
        }
        // Slice T into super-chunks (multiple of CK).  An integrated GPU takes L2-sized ones so qk, ctl, and y stay
        // resident in L2 between prepare -> chunk -> out_norm instead of round-tripping through DRAM, snapped down to a
        // full wave of gdn_prepare_kernel (4 blocks/SM) when within range so no partial tail wave stalls prepare.
        // A discrete GPU (l2 = 0) takes the largest slice the work buffer holds: small slices cost it more time than
        // the DRAM traffic they save.
        const int64_t bytes_per_chunk =
            (int64_t) HK * sizeof(QkChunk) + (int64_t) HV * sizeof(Control) + (int64_t) CK * HV * S * sizeof(__nv_bfloat16);
        int64_t slice_chunks = kMaxSliceChunks;
        if (l2 > 0) {
            slice_chunks = ((int64_t) l2 * 3 / 10) / bytes_per_chunk;
            const int64_t prep_wave = (int64_t) 4 * n / HK;
            if (prep_wave > 0 && slice_chunks >= prep_wave)
                slice_chunks = (slice_chunks / prep_wave) * prep_wave;
            if (slice_chunks < 8) slice_chunks = 8;
            if (slice_chunks > kMaxSliceChunks) slice_chunks = kMaxSliceChunks;
        }
        const int64_t slice_step = slice_chunks * CK;
        const int stripe = pick_stripe(HV, n, sizeof(In) == 2);
        const bool tp_norm = yq && g_amax_hook != nullptr;
        // On the BF16 entry point without a TP hook, callers consume only the closing norm output (y8/yq/yn16/yh), not
        // raw y; reusing y[0..slice_T) across slices keeps the intermediate y tile in L2 and avoids DRAM writebacks.
        const bool reuse_y = std::is_same_v<In, __nv_bfloat16> && !tp_norm && (yq || y8 || yn16 || y16);
        for (int64_t t0 = 0; t0 < T;) {
            int64_t slice_T_64 = T - t0 < slice_step ? T - t0 : slice_step;
            const int64_t rem = T - (t0 + slice_T_64);
            if (rem > 0 && rem <= slice_step / 4 && (slice_T_64 + rem + CK - 1) / CK <= kMaxSliceChunks)
                slice_T_64 += rem;
            const int slice_T = (int) slice_T_64;
            const int chunks = (slice_T + CK - 1) / CK;
            const int64_t tok_off = t0 * HV * S;
            __nv_bfloat16* y_slice = reuse_y ? y : y + tok_off;
            QkChunk* qk = static_cast<QkChunk*>(work);
            Control* ctl = reinterpret_cast<Control*>(qk + (int64_t) HK * chunks);
            gdn_prepare_kernel<In, HK, HV><<<(unsigned) (HK * chunks), NTH, 0, s>>>(
                history, qkv, conv_w, gate, beta, eps, (int) t0, slice_T, qk, ctl);
            switch (stripe) {
            case 8: launch_chunk<In, HK, HV, 8>(state, history, qkv, conv_w, qk, ctl, y_slice, (int) t0, slice_T, dev, s); break;
            case 16: launch_chunk<In, HK, HV, 16>(state, history, qkv, conv_w, qk, ctl, y_slice, (int) t0, slice_T, dev, s); break;
            case 32: launch_chunk<In, HK, HV, 32>(state, history, qkv, conv_w, qk, ctl, y_slice, (int) t0, slice_T, dev, s); break;
            default: launch_chunk<In, HK, HV, 64>(state, history, qkv, conv_w, qk, ctl, y_slice, (int) t0, slice_T, dev, s); break;
            }
            if (!tp_norm) {
                if (yq)
                    gdn_out_norm_token_kernel<In, NormOut::I8, HV><<<(unsigned) slice_T, NT, 0, s>>>(
                        z + tok_off, gamma, eps, y_slice, reinterpret_cast<uint8_t*>(yq + tok_off), yq_scale + t0,
                        nullptr, nullptr, nullptr, nullptr, act);
                else if (y8)
                    gdn_out_norm_token_kernel<In, NormOut::E4M3, HV><<<(unsigned) slice_T, NT, 0, s>>>(
                        z + tok_off, gamma, eps, y_slice, y8 + tok_off, y8_scale + t0, nullptr, nullptr, nullptr,
                        nullptr, act);
                else if (yn16)
                    gdn_out_norm_token_kernel<In, NormOut::Bf16, HV><<<(unsigned) slice_T, NT, 0, s>>>(
                        z + tok_off, gamma, eps, y_slice, nullptr, nullptr,
                        reinterpret_cast<__nv_bfloat16*>(yn16 + tok_off), rowmax ? rowmax + t0 : nullptr, nullptr,
                        nullptr, act);
                else if (y16 || yn)
                    gdn_out_norm_token_kernel<In, NormOut::Half, HV><<<(unsigned) slice_T, NT, 0, s>>>(
                        z + tok_off, gamma, eps, y_slice, nullptr, nullptr, nullptr, nullptr,
                        y16 ? y16 + tok_off : nullptr, yn ? yn + tok_off : nullptr, act);
                if (yq && y16)
                    gdn_out_norm_token_kernel<In, NormOut::Half, HV><<<(unsigned) slice_T, NT, 0, s>>>(
                        z + tok_off, gamma, eps, y_slice, nullptr, nullptr, nullptr, nullptr, y16 + tok_off, nullptr,
                        act);
            }
            t0 += slice_T;
        }
        gdn_conv_hist_kernel<In, HK, HV><<<C / 128, 128, 0, s>>>(history, qkv, T);
        if (tp_norm) {
            const GdnRowAmaxHook& h = *g_amax_hook;
            cudaMemsetAsync(h.buf, 0, (size_t) 2 * T * sizeof(float), s);
            gdn_out_norm_token_kernel<In, NormOut::I8, HV><<<(unsigned) T, NT, 0, s>>>(
                z, gamma, eps, y, reinterpret_cast<uint8_t*>(yq), yq_scale, nullptr, nullptr, nullptr, nullptr, act,
                h.buf + (size_t) h.rank * T, nullptr);
            h.exchange(h.user, h.buf, 2 * T, s);
            gdn_out_norm_token_kernel<In, NormOut::I8, HV><<<(unsigned) T, NT, 0, s>>>(
                z, gamma, eps, y, reinterpret_cast<uint8_t*>(yq), yq_scale, nullptr, nullptr, nullptr, nullptr, act,
                nullptr, h.buf);
        }
    }
    check("gdn_recurrence");
}
}  // namespace

void gdn_recurrence(float* state, float* history, const float* qkv, const float* conv_w, const float* gate,
                    const float* beta, const float* z, const float* gamma, float eps, void* work, void* y,
                    uint16_t* y16, int64_t T, void* stream, GdnGate act, float* yn, uint8_t* y8, float* y8_scale,
                    int v_heads, int8_t* yq, float* yq_scale) {
    if (v_heads == 16)
        recurrence_impl<float, 8, 16>(state, history, qkv, conv_w, gate, beta, z, gamma, eps, work,
                                      static_cast<__nv_bfloat16*>(y), y16, T, stream, act, yn, y8, y8_scale, nullptr,
                                      nullptr, yq, yq_scale);
    else if (v_heads == 32)
        recurrence_impl<float, 16, 32>(state, history, qkv, conv_w, gate, beta, z, gamma, eps, work,
                                       static_cast<__nv_bfloat16*>(y), y16, T, stream, act, yn, y8, y8_scale, nullptr,
                                       nullptr, yq, yq_scale);
    else if (v_heads == 64)
        recurrence_impl<float, 16, 64>(state, history, qkv, conv_w, gate, beta, z, gamma, eps, work,
                                       static_cast<__nv_bfloat16*>(y), y16, T, stream, act, yn, y8, y8_scale, nullptr,
                                       nullptr, yq, yq_scale);
    else
        recurrence_impl<float, 16, 48>(state, history, qkv, conv_w, gate, beta, z, gamma, eps, work,
                                       static_cast<__nv_bfloat16*>(y), y16, T, stream, act, yn, y8, y8_scale, nullptr,
                                       nullptr, yq, yq_scale);
}

void gdn_recurrence_bf16(float* state, float* history, const uint16_t* qkv, const float* conv_w, const float* gate,
                         const float* beta, const uint16_t* z, const float* gamma, float eps, void* work, void* y,
                         int64_t T, void* stream, GdnGate act, uint8_t* y8, float* y8_scale, uint16_t* yn16,
                         float* rowmax, int v_heads, int8_t* yq, float* yq_scale, uint16_t* yh) {
    const auto* qb = reinterpret_cast<const __nv_bfloat16*>(qkv);
    const auto* zb = reinterpret_cast<const __nv_bfloat16*>(z);
    if (v_heads == 16)
        recurrence_impl<__nv_bfloat16, 8, 16>(state, history, qb, conv_w, gate, beta, zb, gamma, eps, work,
                                              static_cast<__nv_bfloat16*>(y), yh, T, stream, act, nullptr, y8, y8_scale,
                                              yn16, rowmax, yq, yq_scale);
    else if (v_heads == 32)
        recurrence_impl<__nv_bfloat16, 16, 32>(state, history, qb, conv_w, gate, beta, zb, gamma, eps, work,
                                               static_cast<__nv_bfloat16*>(y), yh, T, stream, act, nullptr, y8,
                                               y8_scale, yn16, rowmax, yq, yq_scale);
    else if (v_heads == 64)
        recurrence_impl<__nv_bfloat16, 16, 64>(state, history, qb, conv_w, gate, beta, zb, gamma, eps, work,
                                               static_cast<__nv_bfloat16*>(y), yh, T, stream, act, nullptr, y8,
                                               y8_scale, yn16, rowmax, yq, yq_scale);
    else
        recurrence_impl<__nv_bfloat16, 16, 48>(state, history, qb, conv_w, gate, beta, zb, gamma, eps, work,
                                               static_cast<__nv_bfloat16*>(y), yh, T, stream, act, nullptr, y8,
                                               y8_scale, yn16, rowmax, yq, yq_scale);
}

void gdn_prompt_warm() {
    cudaFuncAttributes a;
    (void) cudaFuncGetAttributes(&a, gdn_gates_kernel<32>);
    (void) cudaGetLastError();
}

}  // namespace basalt::kernels
