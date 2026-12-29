// src/kernels/cuda/gdn_prompt.cu - the prompt path's GDN (include/basalt/kernels/gdn_prompt.hpp): gates, conv, and the
// gated delta rule in chunks of 16 tokens on the tensor cores.
// Per chunk and key head, gdn_prepare_kernel convolves q/k and builds the L2-normalized BF16 q/k packet, and per value
// head the within-chunk solve (I + L)^-1 diag(beta), the decayed q.k products and the cumulative decays;
// gdn_chunk_kernel then convolves the values and carries the FP32 state across the chunks: prediction K S and history
// Q S (TF32 / BF16 MMA), the residual through the solve, the output, and S = decay S + K^T diag(suffix) Delta.
// Adapted from Infernix (Ian Ranson and contributors), src/ops/linear_attention/gated_delta_net/chunked/,
// Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/backend/cuda/turing/turing_copy.cuh"
#include "basalt/backend/cuda/turing/turing_mma.cuh"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/prefill/i8_rows.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <type_traits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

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
// solve = (I + L)^-1 diag(beta), mqk_ij = exp(G_i - G_j) q_i.k_j (j <= i).
struct alignas(128) Control {
    float solve[CK * CK];
    float mqk[CK * CK];
    float prefix[CK];   // exp(G_i)
    float suffix[CK];   // exp(G_last - G_i)
};
static_assert(sizeof(QkChunk) == 8192 && sizeof(Control) == 2176, "packet sizes");

__host__ __device__ constexpr int vector_index(int row, int col) { return row * S + (col ^ (row * 8)); }
// a 16 x 16 matrix in TF32 MMA A-fragment order: lane (row % 8, col % 8 / 2) holds, per 8 columns, (row, even col),
// (row + 8, even col), (row, odd col), (row + 8, odd col) as one 16-byte word (ninfer's control_fragment_index)
__host__ __device__ constexpr int fragment_index(int row, int col) {
    return (col / 8 * 32 + (row % 8) * 4 + (col % 8) / 2) * 4 + (col % 2) * 2 + row / 8;
}

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "r"(__float_as_uint(hi)), "r"(__float_as_uint(lo)));
    return out;
#else
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
#endif
}
__device__ __forceinline__ uint32_t bf16x2_to_f16x2_clamped(uint32_t v) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
    const __half2 h = __float22half2_rn(
        make_float2(fminf(fmaxf(f.x, -65504.0f), 65504.0f), fminf(fmaxf(f.y, -65504.0f), 65504.0f)));
    return *reinterpret_cast<const uint32_t*>(&h);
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const uint32_t ah[4] = {
        bf16x2_to_f16x2_clamped(a0),
        bf16x2_to_f16x2_clamped(a1),
        bf16x2_to_f16x2_clamped(a2),
        bf16x2_to_f16x2_clamped(a3),
    };
    const uint32_t bh0 = bf16x2_to_f16x2_clamped(b0);
    const uint32_t bh1 = bf16x2_to_f16x2_clamped(b1);
    basalt::backend::cuda::turing::mma_m16n8k16_f32_f16_emu(c, ah, bh0, bh1);
#else
    (void) c; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}
__device__ __forceinline__ void mma_tf32(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__)
    // Exact FP32 warp-shuffle emulation matching m16n8k8.row.col.f32.tf32.tf32.f32 lane layout:
    //   g = lane >> 2, t = lane & 3
    //   A: a0=(g, t), a1=(g+8, t), a2=(g, t+4), a3=(g+8, t+4)
    //   B: b0=(t, g), b1=(t+4, g)
    //   C: c0=(g, 2t), c1=(g, 2t+1), c2=(g+8, 2t), c3=(g+8, 2t+1)
    const int lane = (int) (threadIdx.x & 31);
    const int g = lane >> 2, t = lane & 3;
    const float fa0 = __uint_as_float(a0), fa1 = __uint_as_float(a1);
    const float fa2 = __uint_as_float(a2), fa3 = __uint_as_float(a3);
    const float fb0 = __uint_as_float(b0), fb1 = __uint_as_float(b1);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int src_a = (g << 2) | k;
        const int src_b0 = ((2 * t) << 2) | k;
        const int src_b1 = ((2 * t + 1) << 2) | k;
        const float ak0 = __shfl_sync(0xffffffffu, fa0, src_a);
        const float ak1 = __shfl_sync(0xffffffffu, fa1, src_a);
        const float ak2 = __shfl_sync(0xffffffffu, fa2, src_a);
        const float ak3 = __shfl_sync(0xffffffffu, fa3, src_a);
        const float b0c0 = __shfl_sync(0xffffffffu, fb0, src_b0);
        const float b0c1 = __shfl_sync(0xffffffffu, fb0, src_b1);
        const float b1c0 = __shfl_sync(0xffffffffu, fb1, src_b0);
        const float b1c1 = __shfl_sync(0xffffffffu, fb1, src_b1);
        c[0] = fmaf(ak0, b0c0, fmaf(ak2, b1c0, c[0]));
        c[1] = fmaf(ak0, b0c1, fmaf(ak2, b1c1, c[1]));
        c[2] = fmaf(ak1, b0c0, fmaf(ak3, b1c0, c[2]));
        c[3] = fmaf(ak1, b0c1, fmaf(ak3, b1c1, c[3]));
    }
#else
    (void) c; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}
__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(bytes));
#elif defined(__CUDA_ARCH__)
    if (bytes == 16) basalt::backend::cuda::turing::sync_copy_16(dst, src);
    else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
#else
    (void) dst; (void) src; (void) bytes;
#endif
}
// FP32 or BF16 activations (a dense prompt chunk passes BF16 rows, a caller on the FP32 path FP32)
__device__ __forceinline__ float ld1(const float* p) { return *p; }
__device__ __forceinline__ float ld1(const __nv_bfloat16* p) { return __bfloat162float(*p); }

// The 4-tap causal conv + SiLU of one channel at token t from its inputs t-3 .. t (the history before the call's first
// token), rounded as the activations are stored: the conv runs inside the kernels that read its output.
__device__ __forceinline__ float round_as(float v, const float*) { return v; }
__device__ __forceinline__ float round_as(float v, const __nv_bfloat16*) { return __bfloat162float(__float2bfloat16_rn(v)); }
template <class In>
__device__ __forceinline__ float conv_silu(float v0, float v1, float v2, float x, const float (&w)[4]) {
    const float s = __fmaf_rn(x, w[3], __fmaf_rn(v2, w[2], __fmaf_rn(v1, w[1], __fmul_rn(v0, w[0]))));
    return round_as(s / (1.0f + __expf(-s)), (const In*) nullptr);
}

template <int G> struct PrepareShared {
    QkChunk qk;
    Control control[G];
    float gram[2][CK * CK];   // K K^T and Q K^T before the decays
    float prefix[G][CK];
    float beta[G][CK];
    float lower[G][CK * CK];
    float sumsq[NTH / 32][CK];   // the q (warps 0 .. 3) and k (4 .. 7) rows' squares, per warp
};

// Block (chunk, key head): a thread per q/k channel of the head for the conv and norm.  The q/k conv, norm and Gram
// products once per key head, then the control of each of its value heads (qh, qh + 16, ...).
template <class In, int HK, int HV>
__global__ void __launch_bounds__(NTH, 2) gdn_prepare_kernel(const float* __restrict__ hist, const In* __restrict__ qkv,
                                                             const float* __restrict__ conv_w,
                                                             const float* __restrict__ gate,
                                                             const float* __restrict__ beta, float eps, int t0, int slice_T,
                                                             QkChunk* __restrict__ qk_out, Control* __restrict__ ctl_out) {
    constexpr int C = conv_channels<HK, HV>(), G = HV / HK;
    static_assert(CK * G <= 64, "gdn_prepare_kernel warp phases assume at most 64 decay lanes");
    __shared__ PrepareShared<G> sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qh = blockIdx.x % HK, chunk = blockIdx.x / HK;
    const int start = t0 + chunk * CK, length = min(CK, t0 + slice_T - start);
    // the conv: thread = channel (q for warps 0 .. 3, k for 4 .. 7), sliding down the chunk's rows
    const int col = tid & (S - 1), ch = (tid < S ? 0 : HK * S) + qh * S + col;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    const auto input = [&](int t) { return t >= 0 ? ld1(qkv + (int64_t) t * C + ch) : hist[ch * 3 + t + 3]; };
    float x0 = input(start - 3), x1 = input(start - 2), x2 = input(start - 1), v[CK];
#pragma unroll
    for (int r = 0; r < CK; ++r) {
        const float x = r < length ? ld1(qkv + (int64_t) (start + r) * C + ch) : 0.0f;
        v[r] = r < length ? conv_silu<In>(x0, x1, x2, x, w) : 0.0f;
        x0 = x1; x1 = x2; x2 = x;
    }
    // each row's L2 norm over the head's 128 channels: warp sums, then the four warps of q (k)
#pragma unroll
    for (int r = 0; r < CK; ++r) {
        float sq = v[r] * v[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) sm.sumsq[warp][r] = sq;
    }
    __syncthreads();
    {
        const int w0 = tid < S ? 0 : 4, i = lane % CK;
        const float norm = rsqrtf(sm.sumsq[w0][i] + sm.sumsq[w0 + 1][i] + sm.sumsq[w0 + 2][i] +
                                  sm.sumsq[w0 + 3][i] + eps);
        __nv_bfloat16* dst = tid < S ? sm.qk.q : sm.qk.k;
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            const float inv = __shfl_sync(0xffffffffu, norm, r);
            dst[vector_index(r, col)] = __float2bfloat16_rn(v[r] * inv);
        }
    }
    __syncthreads();
    // Run three independent phases concurrently after sm.qk is ready:
    //   warps 0..1: K K^T and Q K^T into sm.gram
    //   warps 2..3 (first CK*G lanes): gate/beta loads and cumulative decays
    //   warps 4..7: stream sm.qk to qk_out
    const int chunks = (slice_T + CK - 1) / CK;
    if (tid < 64) {
        const __nv_bfloat16* a = tid < 32 ? sm.qk.k : sm.qk.q;
        float acc[2][4] = {};
#pragma unroll
        for (int off = 0; off < S; off += 16) {
            unsigned af[4];
            ldsm_x4(af[0], af[1], af[2], af[3],
                    smem_addr(a + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, off + (lane >> 4) * 8)));
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                unsigned b[2];
                ldsm_x2(b[0], b[1], smem_addr(sm.qk.k + vector_index(n * 8 + (lane & 7), off + ((lane >> 3) & 1) * 8)));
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
        sm.control[j].prefix[i] = ex2(g * kLog2E);
        const float last = __shfl_sync(mask, g, CK - 1, CK);
        sm.control[j].suffix[i] = ex2((last - g) * kLog2E);
    } else if (tid >= 128) {
        uint4* qd = reinterpret_cast<uint4*>(qk_out + (int64_t) qh * chunks + chunk);
        const uint4* qs4 = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
        for (int i = tid - 128; i < (int) (sizeof(QkChunk) / 16); i += 128) qd[i] = qs4[i];
    }
    __syncthreads();
    for (int e = tid; e < G * CK * CK; e += NTH) {
        const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
        // no exponential above the diagonal: the gate sums can be large negatives
        const float decay = r >= c ? ex2((sm.prefix[j][r] - sm.prefix[j][c]) * kLog2E) : 0.0f;
        const float kk = r >= c ? sm.gram[0][r * CK + c] * decay : 0.0f;
        sm.lower[j][r * CK + c] = r > c ? sm.beta[j][r] * kk : 0.0f;
        sm.control[j].mqk[fragment_index(r, c)] = r >= c ? sm.gram[1][r * CK + c] * decay : 0.0f;
    }
    __syncthreads();
    // Each column of (I + L)^-1 depends only on its own earlier rows; warps 2..7 stream the already-finished
    // mqk/prefix/suffix tail of Control while warps 0..1 run the triangular solve.
    constexpr int CW = (int) (sizeof(Control) / 16);
    constexpr int SW = (int) (sizeof(sm.control[0].solve) / 16);
    constexpr int TW = CW - SW;
    if (tid < G * CK) {
        const int head = tid / CK, c = tid % CK;
        const float* lower = sm.lower[head];
        const float scale = sm.beta[head][c];
        float column[CK];
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            float v = r == c ? 1.0f : 0.0f;
#pragma unroll
            for (int j = 0; j < r; ++j) v = fmaf(-lower[r * CK + j], column[j], v);
            column[r] = v;
            sm.control[head].solve[fragment_index(r, c)] = v * scale;
        }
    } else if (tid >= 64) {
        for (int e = tid - 64; e < G * TW; e += NTH - 64) {
            const int j = e / TW, w = SW + (e % TW);
            reinterpret_cast<uint4*>(ctl_out + (int64_t) (qh + j * HK) * chunks + chunk)[w] =
                reinterpret_cast<const uint4*>(&sm.control[j])[w];
        }
    }
    __syncthreads();
    for (int e = tid; e < G * SW; e += NTH) {
        const int j = e / SW, w = e % SW;
        reinterpret_cast<uint4*>(ctl_out + (int64_t) (qh + j * HK) * chunks + chunk)[w] =
            reinterpret_cast<const uint4*>(&sm.control[j])[w];
    }
}

// ---------------------------------------------------------------- the recurrence
// Block (value head, DV-column stripe): DV / 8 consumer warps, warp w owning value columns 8 w .. 8 w + 7 of the
// stripe and all 128 key rows of the state in its MMA accumulators, and one producer warp that streams the chunks
// through a ring of stages (the q/k and control packets by cp.async, the values through the conv).  A consumer never
// waits on another: the state goes from accumulator to MMA operand by movmatrix transposes and the 16 x 16 products
// gather their operand rows by shuffles, so a chunk has no block barrier.  The stripe width comes from a cost model
// of the 5090 (pick_stripe).  Pipeline, warp-local state and stripe cost model adapted from ninfer (Neroued and
// contributors), src/ops/linear_attention/gated_delta_net/recurrence/rtx5090/chunk_recurrence.cuh and
// recurrence/rtx5090/plan.cpp, Apache-2.0: see THIRD_PARTY_LICENSES.
struct alignas(16) QkTile {
    __nv_bfloat16 q[CK * S];
    __nv_bfloat16 k[CK * S];
};
struct alignas(16) ControlTile {   // Control without its padding
    float solve[CK * CK];
    float mqk[CK * CK];
    float prefix[CK];
    float suffix[CK];
};
static_assert(sizeof(QkTile) == sizeof(QkChunk) && sizeof(ControlTile) == 2176, "tile sizes");
template <class In, int DV> struct alignas(16) Stage {
    QkTile qk;
    ControlTile control;
    In value[CK * DV];   // the stripe's conv inputs, [token][column] swizzled by value_index
};
template <class In, int HV, int DV> struct ChunkShared {
    // With 48 heads and 32 columns per stripe, 192 blocks share the device. Two BF16 stages let three
    // blocks reside on an SM, which can avoid a final wave on parts with 64 to 95 SMs.
    static constexpr int ST = HV == 48 && DV == 32 && sizeof(In) == 2 ? 2 : 4;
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
__device__ __forceinline__ unsigned movmatrix_t(unsigned pair) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(pair));
    return v;
}
// The 8 x 8 transpose of an accumulator pair, FP32 kept: the two 16-bit halves move separately.  Lane (g, t) holding
// X[g][2t], X[g][2t+1] gets X[2t][g] (lo) and X[2t+1][g] (hi).
__device__ __forceinline__ void transpose_fp32(float x, float y, float& lo, float& hi) {
    const unsigned a = __float_as_uint(x), b = __float_as_uint(y);
    const unsigned low = movmatrix_t(__byte_perm(a, b, 0x5410)), high = movmatrix_t(__byte_perm(a, b, 0x7632));
    lo = __uint_as_float(__byte_perm(low, high, 0x5410));
    hi = __uint_as_float(__byte_perm(low, high, 0x7632));
}

__device__ __forceinline__ void load_bf16_a(const __nv_bfloat16* p, int k, int lane, unsigned (&a)[4]) {
    ldsm_x4(a[0], a[1], a[2], a[3], smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8)));
}
__device__ __forceinline__ void load_bf16_at(const __nv_bfloat16* p, int key, int lane, unsigned (&a)[4]) {
    ldsm_x4_t(a[0], a[1], a[2], a[3], smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8)));
}
// acc += M[16 x 16] x X[16 x 8], X in accumulator layout (lane (g, t): rows g and g + 8, columns 2t and 2t + 1),
// M in TF32 A-fragment order (fragment_index).  The B operand is X transposed with FP32 kept, the inner coordinate in
// the order 2t, 2t + 1 that M's fragments follow.
__device__ __forceinline__ void matrix_x(float (&acc)[4], const float* m, const float (&x)[4], int lane) {
    float lo0, hi0, lo1, hi1;
    transpose_fp32(x[0], x[1], lo0, hi0);
    transpose_fp32(x[2], x[3], lo1, hi1);
    const uint4 a0 = *reinterpret_cast<const uint4*>(m + lane * 4), a1 = *reinterpret_cast<const uint4*>(m + (32 + lane) * 4);
    mma_tf32(acc, a0.x, a0.y, a0.z, a0.w, __float_as_uint(lo0), __float_as_uint(hi0));
    mma_tf32(acc, a1.x, a1.y, a1.z, a1.w, __float_as_uint(lo1), __float_as_uint(hi1));
}

// The producer only copies: the q/k and control packets and the stripe's raw value rows (zero past T).
template <class In, int HK, int HV, int DV>
__device__ __forceinline__ void produce(ChunkShared<In, HV, DV>& sm, const In* __restrict__ qkv, const QkChunk* __restrict__ qk,
                                        const Control* __restrict__ ctl, int head, int vstart, int chunks, int t0, int slice_T,
                                        int lane) {
    constexpr int C = conv_channels<HK, HV>();
    constexpr int PER_ROW = DV * (int) sizeof(In) / 16, EL = 16 / (int) sizeof(In);   // 16-byte pieces a row, values a piece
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
            cp16(st.value + value_index<DV>(row, col), vsrc + (int64_t) (t < t_end ? t : 0) * C + col, t < t_end ? 16 : 0);
        }
        mbar_arrive_cp_async(&sm.full[slot]);
    }
}

__device__ __forceinline__ float2 ld2(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 ld2(const __nv_bfloat16* p) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p)); }

// The consumers convolve their own values: lane (g, t) the rows g and g + 8 of its columns 2t, 2t + 1, from the rows
// g - 3 .. g and g + 5 .. g + 8; the rows before the chunk are the previous chunk's 13 .. 15 (lanes g = 5 .. 7 keep
// their row g + 8), or the history before the first.
template <class In, int HK, int HV, int DV>
__device__ __forceinline__ void consume(ChunkShared<In, HV, DV>& sm, float* __restrict__ state, const float* __restrict__ hist,
                                        const In* __restrict__ qkv, const float* __restrict__ conv_w,
                                        __nv_bfloat16* __restrict__ y, int head, int vstart, int chunks, int t0,
                                        int slice_T, int warp, int lane) {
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
            prev[i] = make_float2(__shfl_sync(0xffffffffu, last.x, (5 + i) * 4 + t), __shfl_sync(0xffffffffu, last.y, (5 + i) * 4 + t));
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
        // Delta = solve R
        float d[4] = {};
        matrix_x(d, p.solve, r, lane);
        // out = diag(prefix) Q S + mqk Delta
        hist_acc[0] *= p.prefix[g]; hist_acc[1] *= p.prefix[g];
        hist_acc[2] *= p.prefix[g + 8]; hist_acc[3] *= p.prefix[g + 8];
        matrix_x(hist_acc, p.mqk, d, lane);
        {
            const int t_rel = chunk * CK + g;
            __nv_bfloat16* o = y + ((int64_t) t_rel * HV + head) * S + vstart + col;
            if (live0) *reinterpret_cast<__nv_bfloat162*>(o) = __floats2bfloat162_rn(hist_acc[0] * scale, hist_acc[1] * scale);
            if (live1)
                *reinterpret_cast<__nv_bfloat162*>(o + (int64_t) 8 * HV * S) = __floats2bfloat162_rn(hist_acc[2] * scale, hist_acc[3] * scale);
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
__global__ void __launch_bounds__((DV / 8 + 1) * 32) gdn_chunk_kernel(float* __restrict__ state, const float* __restrict__ hist,
                                                                     const In* __restrict__ qkv,
                                                                     const float* __restrict__ conv_w,
                                                                     const QkChunk* __restrict__ qk,
                                                                     const Control* __restrict__ ctl,
                                                                     __nv_bfloat16* __restrict__ y, int t0, int slice_T) {
    constexpr int ST = ChunkShared<In, HV, DV>::ST;
    constexpr int NC = DV / 8;   // consumer warps
    extern __shared__ __align__(16) unsigned char backing[];
    auto& sm = *reinterpret_cast<ChunkShared<In, HV, DV>*>(backing);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.x / (S / DV), vstart = (blockIdx.x % (S / DV)) * DV;
    const int chunks = (slice_T + CK - 1) / CK;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    // Turing/Ampere-without-sm_90 fallback: synchronous per-chunk staging with __syncthreads() (no mbarrier / cluster fence).
    constexpr int C = conv_channels<HK, HV>();
    constexpr int PER_ROW = DV * (int) sizeof(In) / 16, EL = 16 / (int) sizeof(In);
    constexpr int MT = S / 16;
    const QkChunk* qsrc = qk + (int64_t) (head % HK) * chunks;
    const Control* csrc = ctl + (int64_t) head * chunks;
    const In* vsrc = qkv + 2 * HK * S + head * S + vstart;
    const int t_end = t0 + slice_T;

    const int g = lane / 4, t = lane & 3;
    const size_t rs = (size_t) HV * S;
    const float scale = rsqrtf((float) S);
    const int col = warp * 8 + t * 2;
    float st[MT][4] = {};
    float w0[4] = {}, w1[4] = {};
    float2 last = make_float2(0.0f, 0.0f);
    if (warp < NC) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int key = m * 16 + g, v = head * S + vstart + col;
            const float2 a = *reinterpret_cast<const float2*>(state + key * rs + v);
            const float2 b = *reinterpret_cast<const float2*>(state + (key + 8) * rs + v);
            st[m][0] = a.x; st[m][1] = a.y; st[m][2] = b.x; st[m][3] = b.y;
        }
        const int ch = 2 * HK * S + head * S + vstart + col;
#pragma unroll
        for (int i = 0; i < 4; ++i) { w0[i] = conv_w[ch * 4 + i]; w1[i] = conv_w[(ch + 1) * 4 + i]; }
        if (g >= 5) {
            if (t0 > 0) last = ld2(qkv + (int64_t) (t0 + g - 8) * C + ch);
            else last = make_float2(hist[ch * 3 + g - 5], hist[(ch + 1) * 3 + g - 5]);
        }
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
        Stage<In, DV>& sg = sm.stage[0];
        if (warp == NC) {
            const uint4* qs = reinterpret_cast<const uint4*>(qsrc + chunk);
            uint4* qd = reinterpret_cast<uint4*>(&sg.qk);
#pragma unroll
            for (int i = lane; i < (int) (sizeof(QkTile) / 16); i += 32) cp16(qd + i, qs + i, 16);
            const uint4* cs = reinterpret_cast<const uint4*>(csrc + chunk);
            uint4* cd = reinterpret_cast<uint4*>(&sg.control);
#pragma unroll
            for (int i = lane; i < (int) (sizeof(ControlTile) / 16); i += 32) cp16(cd + i, cs + i, 16);
#pragma unroll
            for (int i = lane; i < CK * PER_ROW; i += 32) {
                const int row = i / PER_ROW, vcol = (i % PER_ROW) * EL, tv = t0 + chunk * CK + row;
                cp16(sg.value + value_index<DV>(row, vcol), vsrc + (int64_t) (tv < t_end ? tv : 0) * C + vcol,
                     tv < t_end ? 16 : 0);
            }
        }
        __syncthreads();
        if (warp < NC) {
            float2 prev[3];
#pragma unroll
            for (int i = 0; i < 3; ++i)
                prev[i] = make_float2(__shfl_sync(0xffffffffu, last.x, (5 + i) * 4 + t),
                                      __shfl_sync(0xffffffffu, last.y, (5 + i) * 4 + t));
            const ControlTile& p = sg.control;
            float hist_acc[4] = {}, pred[4] = {};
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
            float2 x[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = g - 3 + i;
                x[i] = row >= 0 ? ld2(sg.value + value_index<DV>(row, col))
                                : (row == -3 ? prev[0] : (row == -2 ? prev[1] : prev[2]));
                x[4 + i] = ld2(sg.value + value_index<DV>(g + 5 + i, col));
            }
            last = x[7];
            const bool live0 = chunk * CK + g < slice_T, live1 = chunk * CK + g + 8 < slice_T;
            const float v00 = live0 ? conv_silu<In>(x[0].x, x[1].x, x[2].x, x[3].x, w0) : 0.0f;
            const float v01 = live0 ? conv_silu<In>(x[0].y, x[1].y, x[2].y, x[3].y, w1) : 0.0f;
            const float v10 = live1 ? conv_silu<In>(x[4].x, x[5].x, x[6].x, x[7].x, w0) : 0.0f;
            const float v11 = live1 ? conv_silu<In>(x[4].y, x[5].y, x[6].y, x[7].y, w1) : 0.0f;
            const float r[4] = {v00 - p.prefix[g] * pred[0], v01 - p.prefix[g] * pred[1],
                                v10 - p.prefix[g + 8] * pred[2], v11 - p.prefix[g + 8] * pred[3]};
            float d[4] = {};
            matrix_x(d, p.solve, r, lane);
            hist_acc[0] *= p.prefix[g]; hist_acc[1] *= p.prefix[g];
            hist_acc[2] *= p.prefix[g + 8]; hist_acc[3] *= p.prefix[g + 8];
            matrix_x(hist_acc, p.mqk, d, lane);
            {
                const int t_rel = chunk * CK + g;
                __nv_bfloat16* o = y + ((int64_t) t_rel * HV + head) * S + vstart + col;
                if (live0)
                    *reinterpret_cast<__nv_bfloat162*>(o) = __floats2bfloat162_rn(hist_acc[0] * scale, hist_acc[1] * scale);
                if (live1)
                    *reinterpret_cast<__nv_bfloat162*>(o + (int64_t) 8 * HV * S) =
                        __floats2bfloat162_rn(hist_acc[2] * scale, hist_acc[3] * scale);
            }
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
        }
        __syncthreads();
    }
    if (warp < NC) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int key = m * 16 + g, v = head * S + vstart + col;
            *reinterpret_cast<float2*>(state + key * rs + v) = make_float2(st[m][0], st[m][1]);
            *reinterpret_cast<float2*>(state + (key + 8) * rs + v) = make_float2(st[m][2], st[m][3]);
        }
    }
#else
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
#endif
}

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

// The output norm rmsnorm(o) * gamma * act(z) over each head's 128 columns, a block per token over all its heads, for
// the out projection.  A warp takes a head at a time, lane l holding columns l, l + 32, l + 64 and l + 96; the sum of
// squares adds the four 32-column warp sums in order.  E4M3: rounded straight to E4M3, scale amax / 448 per token, codes
// v * (448 / amax) rounded to nearest even and saturated (prefill::fp8::quantize's rows, bitwise).  Bf16: rounded to
// BF16 (yn16) with the token's largest |value| as stored (rowmax, for prefill::fp4_dense::quantize_amax).  Half: into
// the FP16 copy (y16) and the FP32 rows (yn), either may be null.  I8: the token's row of an i8_gemm plane
// (prefill/i8_rows.cuh), the codes at codes + t * HV * S and the scale at scales[t].
enum class NormOut { E4M3, I8, Bf16, Half };
constexpr int kNormWarps = 16;
template <class In, NormOut Out, int HV>
__global__ void __launch_bounds__(kNormWarps * 32) gdn_out_norm_token_kernel(const In* __restrict__ z,
                                                                            const float* __restrict__ gamma, float eps,
                                                                            const __nv_bfloat16* __restrict__ y,
                                                                            uint8_t* __restrict__ codes,
                                                                            float* __restrict__ scales,
                                                                            __nv_bfloat16* __restrict__ yn16,
                                                                            float* __restrict__ rowmax, uint16_t* __restrict__ y16,
                                                                            float* __restrict__ yn, GdnGate act,
                                                                            float* __restrict__ amax_out = nullptr,
                                                                            const float* __restrict__ amax_in = nullptr) {
    constexpr bool Keep = Out == NormOut::E4M3 || Out == NormOut::I8;   // the values kept for a rounding by the token amax
    __shared__ float red[kNormWarps];
    constexpr int kNormHeads = (HV + kNormWarps - 1) / kNormWarps;
    const int64_t t = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v[kNormHeads][4];
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < kNormHeads; ++i) {
        const int head = warp + i * kNormWarps;
        if (head >= HV) break;
        const size_t base = (size_t) t * HV * S + (size_t) head * S;
        float oc[4], w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            oc[k] = __bfloat162float(y[base + lane + 32 * k]);
            float sp = oc[k] * oc[k];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
            w[k] = sp;
        }
        const float ss = w[0] + w[1] + w[2] + w[3];
        const float inv = rsqrtf(ss / (float) S + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = lane + 32 * k;
            const float zv = ld1(z + base + col);
            const float val = oc[k] * inv * gamma[col] * (act == GdnGate::Silu ? zv * sigm(zv) : sigm(zv));
            if constexpr (Out == NormOut::Half) {
                if (y16) {
                    float f = val;
                    if constexpr (std::is_same_v<In, __nv_bfloat16>) {
                        // The native projection consumes the BF16 norm row converted to finite FP16.
                        // Keep the intermediate rounding and the old conversion's NaN handling.
                        f = __bfloat162float(__float2bfloat16_rn(val));
                        if (!isnan(f)) f = fminf(fmaxf(f, -65504.0f), 65504.0f);
                    }
                    y16[base + col] = __half_as_ushort(__float2half_rn(f));
                }
                if (yn) yn[base + col] = val;
            } else if constexpr (Keep) {
                v[i][k] = Out == NormOut::I8 ? prefill::i8::round_f16(val) : val;   // I8: the FP16 rows' rounding
                m = fmaxf(m, fabsf(v[i][k]));
            } else {
                const __nv_bfloat16 bv = __float2bfloat16_rn(val);
                yn16[base + col] = bv;
                m = fmaxf(m, fabsf(__bfloat162float(bv)));
            }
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
                int8_t* row = reinterpret_cast<int8_t*>(codes) + (size_t) t * HV * S + (size_t) head * S;
#pragma unroll
                for (int k = 0; k < 4; ++k) row[lane + 32 * k] = prefill::i8::code(v[i][k], q);
            }
        } else if constexpr (Out == NormOut::E4M3) {
            if (threadIdx.x == 0) scales[t] = amax / 448.0f;
            const float q = amax > 0.0f ? 448.0f / amax : 0.0f;
#pragma unroll
            for (int i = 0; i < kNormHeads; ++i) {
                const int head = warp + i * kNormWarps;
                if (head >= HV) break;
                uint8_t* row = codes + (size_t) t * HV * S + (size_t) head * S;
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    row[lane + 32 * k] = (uint8_t) __nv_cvt_float_to_fp8(v[i][k] * q, __NV_SATFINITE, __NV_E4M3);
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
    beta[i] = 1.0f / (1.0f + __expf(-ab[t * 2 * HV + HV + h]));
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
    // For 32 BF16 value heads, prefer one 64-column block per SM to a partial second
    // row of 32-column blocks. The paired blocks set the finish time of the whole wave,
    // which the linear interpolation below underestimates.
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
template <class In, int HK, int HV, int DV> void launch_chunk(float* state, const float* hist, const In* qkv, const float* conv_w,
                                                              const QkChunk* qk, const Control* ctl, __nv_bfloat16* y, int t0,
                                                              int slice_T, int dev, cudaStream_t s) {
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
    return state == S && ((k_heads == 16 && (v_heads == 48 || v_heads == 32 || v_heads == 64)) || (k_heads == 8 && v_heads == 16)) &&
           conv_taps == 4;
}

template <int HV> void gates_impl(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    if (T > 0) gdn_gates_kernel<HV><<<(unsigned) ((T * HV + 255) / 256), 256, 0, (cudaStream_t) stream>>>(ab, dt, ssm_a, gate, beta, T);
    check("gdn_gates");
}
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream, int v_heads) {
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
                     const float* beta, const In* z, const float* gamma, float eps, void* work, __nv_bfloat16* y, uint16_t* y16,
                     int64_t T, void* stream, GdnGate act, float* yn, uint8_t* y8, float* y8_scale,
                     uint16_t* yn16 = nullptr, float* rowmax = nullptr, int8_t* yq = nullptr, float* yq_scale = nullptr) {
    if (T > 0) {
        constexpr int C = conv_channels<HK, HV>();
        constexpr unsigned NT = kNormWarps * 32;
        const cudaStream_t s = (cudaStream_t) stream;
        static std::atomic<int> sms[64];
        static std::atomic<int> l2_bytes[64];
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev < 0 || dev >= 64) { basalt::log::error("basalt", "gdn_recurrence: device %d out of range", dev); std::abort(); }
        int n = sms[dev].load(std::memory_order_relaxed);
        int l2 = l2_bytes[dev].load(std::memory_order_relaxed);
        if (!n) {
            cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
            cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
            sms[dev].store(n, std::memory_order_relaxed);
            l2_bytes[dev].store(l2, std::memory_order_relaxed);
        }
        // Slice T into L2-sized super-chunks (multiple of CK) so qk, ctl, and y stay resident in L2 between
        // prepare -> chunk -> out_norm instead of round-tripping through DRAM.  Snap down to a full wave of
        // gdn_prepare_kernel (4 blocks/SM) when within range so no partial tail wave stalls prepare.
        const int64_t bytes_per_chunk =
            (int64_t) HK * sizeof(QkChunk) + (int64_t) HV * sizeof(Control) + (int64_t) CK * HV * S * sizeof(__nv_bfloat16);
        int64_t slice_chunks = l2 > 0 ? ((int64_t) l2 * 3 / 10) / bytes_per_chunk : 24;
        const int64_t prep_wave = (int64_t) 4 * n / HK;
        if (prep_wave > 0 && slice_chunks >= prep_wave)
            slice_chunks = (slice_chunks / prep_wave) * prep_wave;
        if (slice_chunks < 8) slice_chunks = 8;
        if (slice_chunks > kMaxSliceChunks) slice_chunks = kMaxSliceChunks;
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
                if (yq && y16)   // the plane's rows in FP16 too, before the next slice reuses y
                    gdn_out_norm_token_kernel<In, NormOut::Half, HV><<<(unsigned) slice_T, NT, 0, s>>>(
                        z + tok_off, gamma, eps, y_slice, nullptr, nullptr, nullptr, nullptr, y16 + tok_off, nullptr, act);
            }
            t0 += slice_T;
        }
        // the history after the chunk, once all slices have read the one before it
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
                    const float* beta, const float* z, const float* gamma, float eps, void* work, void* y, uint16_t* y16,
                    int64_t T, void* stream, GdnGate act, float* yn, uint8_t* y8, float* y8_scale, int v_heads, int8_t* yq,
                    float* yq_scale) {
    if (v_heads == 16)
        recurrence_impl<float, 8, 16>(state, history, qkv, conv_w, gate, beta, z, gamma, eps, work, static_cast<__nv_bfloat16*>(y), y16, T, stream, act, yn, y8,
                                      y8_scale, nullptr, nullptr, yq, yq_scale);
    else if (v_heads == 32)
        recurrence_impl<float, 16, 32>(state, history, qkv, conv_w, gate, beta, z, gamma, eps, work, static_cast<__nv_bfloat16*>(y), y16, T, stream, act, yn, y8,
                                       y8_scale, nullptr, nullptr, yq, yq_scale);
    else if (v_heads == 64)
        recurrence_impl<float, 16, 64>(state, history, qkv, conv_w, gate, beta, z, gamma, eps, work, static_cast<__nv_bfloat16*>(y), y16, T, stream, act, yn, y8,
                                       y8_scale, nullptr, nullptr, yq, yq_scale);
    else
        recurrence_impl<float, 16, 48>(state, history, qkv, conv_w, gate, beta, z, gamma, eps, work, static_cast<__nv_bfloat16*>(y), y16, T, stream, act, yn, y8,
                                       y8_scale, nullptr, nullptr, yq, yq_scale);
}
void gdn_recurrence_bf16(float* state, float* history, const uint16_t* qkv, const float* conv_w, const float* gate,
                         const float* beta, const uint16_t* z, const float* gamma, float eps, void* work, void* y, int64_t T,
                         void* stream, GdnGate act, uint8_t* y8, float* y8_scale, uint16_t* yn16, float* rowmax, int v_heads,
                         int8_t* yq, float* yq_scale, uint16_t* yh) {
    const auto* qb = reinterpret_cast<const __nv_bfloat16*>(qkv);
    const auto* zb = reinterpret_cast<const __nv_bfloat16*>(z);
    if (v_heads == 16)
        recurrence_impl<__nv_bfloat16, 8, 16>(state, history, qb, conv_w, gate, beta, zb, gamma, eps, work, static_cast<__nv_bfloat16*>(y), yh, T, stream, act,
                                              nullptr, y8, y8_scale, yn16, rowmax, yq, yq_scale);
    else if (v_heads == 32)
        recurrence_impl<__nv_bfloat16, 16, 32>(state, history, qb, conv_w, gate, beta, zb, gamma, eps, work, static_cast<__nv_bfloat16*>(y), yh, T, stream, act,
                                               nullptr, y8, y8_scale, yn16, rowmax, yq, yq_scale);
    else if (v_heads == 64)
        recurrence_impl<__nv_bfloat16, 16, 64>(state, history, qb, conv_w, gate, beta, zb, gamma, eps, work, static_cast<__nv_bfloat16*>(y), yh, T, stream, act,
                                               nullptr, y8, y8_scale, yn16, rowmax, yq, yq_scale);
    else
        recurrence_impl<__nv_bfloat16, 16, 48>(state, history, qb, conv_w, gate, beta, zb, gamma, eps, work, static_cast<__nv_bfloat16*>(y), yh, T, stream, act,
                                               nullptr, y8, y8_scale, yn16, rowmax, yq, yq_scale);
}

void gdn_prompt_warm() {
    cudaFuncAttributes a;
    (void) cudaFuncGetAttributes(&a, gdn_gates_kernel<32>);
    (void) cudaGetLastError();
}
}  // namespace basalt::kernels
