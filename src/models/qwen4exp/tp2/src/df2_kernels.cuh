// Self-contained CUDA kernels for DFlash2 block drafter in basalt-tp2 (Qwen4-35B-A3B, sm_75).
// Ported from Shale's dflash2.cu and adapted for:
//   - arbitrary N (2048 for Qwen4-35B-A3B), dynamic conv groups (4 * N / conv_group),
//   - arbitrary GQA attention (NH=16, NKV=2, GQA=8 for Qwen4) and causal block attention (`causal`),
//   - Q8_0 and Q4_0 selector codebooks (plus BF16),
//   - Q4_0 split draft head (`Q4S`, matching basalt-tp2's `k_q4s`) and Q8_0 split draft head (`Q8S`).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace fnx::df2k {

constexpr int kDf2Rows = 8;
constexpr int kDf2Hd = 128;
constexpr int kDf2Chunk = 128;
constexpr int kDf2MaxChunks = 17;   // ceil((2047 context + 8 block) / 128)
constexpr int kDf2MaxKvGroups = 8;  // max(n_kv * (gqa / 4)) -> 2 * (8 / 4) = 4 <= 8
constexpr int kDf2TopK = 16;
constexpr int kDf2TopBlocks = 64;

inline void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dflash2 kernel %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("dflash2 kernel ") + what + ": " + cudaGetErrorString(e));
    }
}

namespace {

template <int O>
__device__ __forceinline__ float xmov(float v) { return __shfl_xor_sync(0xffffffffu, v, O); }

template <int O>
__device__ __forceinline__ float tplain(float x) {
    if constexpr (O >= 1) { x += xmov<O>(x); return tplain<O / 2>(x); }
    else return x;
}

__host__ __device__ constexpr int log2c(int p) { return p <= 1 ? 0 : p == 2 ? 1 : p == 4 ? 2 : p == 8 ? 3 : p == 16 ? 4 : 5; }

template <int CNT, int O = 16>
__device__ __forceinline__ float tsum(float* v, int lane) {
    if constexpr (CNT > 1) {
        constexpr int H = CNT / 2;
        const bool hi = (lane & O) != 0;
#pragma unroll
        for (int j = 0; j < H; ++j) {
            const float send = hi ? v[j] : v[j + H];
            const float keep = hi ? v[j + H] : v[j];
            v[j] = keep + xmov<O>(send);
        }
        return tsum<H, O / 2>(v, lane);
    } else {
        return tplain<O>(v[0]);
    }
}

template <int P>
__device__ __forceinline__ int tsum_token(int lane) {
    constexpr int L = log2c(P);
    int k = 0;
#pragma unroll
    for (int b = 0; b < L; ++b) k = (k << 1) | ((lane >> (4 - b)) & 1);
    return k;
}

template <int P>
__device__ __forceinline__ int tsum_lane(int k) {
    constexpr int L = log2c(P);
    int lane = 0;
#pragma unroll
    for (int b = 0; b < L; ++b) lane |= ((k >> (L - 1 - b)) & 1) << (4 - b);
    return lane;
}

__device__ __forceinline__ float df2_wave_sum(float v) { return tplain<16>(v); }

__device__ __forceinline__ float df2_wave_max(float v) {
    v = fmaxf(v, xmov<16>(v));
    v = fmaxf(v, xmov<8>(v));
    v = fmaxf(v, xmov<4>(v));
    v = fmaxf(v, xmov<2>(v));
    v = fmaxf(v, xmov<1>(v));
    return v;
}

template <int O>
__device__ __forceinline__ int df2_xmov_i32(int v) { return __shfl_xor_sync(0xffffffffu, v, O); }

template <int O>
__device__ __forceinline__ void df2_topk_step(float& bv, int& bi) {
    const float ov = xmov<O>(bv);
    const int oi = df2_xmov_i32<O>(bi);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

template <int O>
__device__ __forceinline__ void df2_topk_step3(float& bv, int& bi, int& bp) {
    const float ov = xmov<O>(bv);
    const int oi = df2_xmov_i32<O>(bi);
    const int op = df2_xmov_i32<O>(bp);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
}

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }

__global__ void init_h_q8_kernel(const uint8_t* __restrict__ anchor_q8, const float* __restrict__ mask_emb,
                                 float* __restrict__ h, int N, int rows) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || r >= rows) return;
    if (r == 0) {
        const int b = i >> 5, j = i & 31;
        const uint8_t* blk = anchor_q8 + b * 34;
        const uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
        const float d = __half2float(__ushort_as_half(dh));
        h[i] = d * (float) (int8_t) blk[2 + j];
    } else {
        h[(size_t) r * N + i] = mask_emb[i];
    }
}

__global__ void copy_i32_kernel(int32_t* __restrict__ dst, const int32_t* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void copy_tap_kernel(const float* __restrict__ src, int src_stride, float* __restrict__ dst, int dst_stride, int rows, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i < N && r < rows) dst[(size_t) r * dst_stride + i] = src[(size_t) r * src_stride + i];
}

__global__ void iota_pos_kernel(int32_t* __restrict__ pos, int32_t pos0, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) pos[i] = pos0 + i;
}

__global__ void rope_inv_kernel(float theta, double* __restrict__ inv) {
    const int i = threadIdx.x;
    inv[i] = pow((double) theta, -(double) (2 * i) / (double) kDf2Hd);
}

__global__ void rope_table_inv_kernel(const int32_t* __restrict__ pos, int rows, const double* __restrict__ inv_tab, float* __restrict__ table) {
    const int r = blockIdx.x, i = threadIdx.x;
    if (r >= rows) return;
    const double inv = inv_tab[i];
    double ang = (double) pos[r] * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);
    float s, c;
    sincosf((float) ang, &s, &c);
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

// quantize one 32-block of one row to planar layout (a warp: lane = element)
__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int lane = threadIdx.x & 31;
    const float amax = df2_wave_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int q = __float2int_rn(v * inv);
    xq[(size_t) col * K + blk * 32 + lane] = (int8_t) q;
    if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
}

__global__ void quant_rows_kernel(const float* __restrict__ x, int K, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), col = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= K) return;
    quant_block(x[(size_t) col * K + blk * 32 + lane], blk, col, K, xq, xd);
}

__global__ void rms_quant_kernel(const float* __restrict__ h, const float* __restrict__ gamma, float* __restrict__ xn, int N, float eps,
                                 int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int col = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) { const float v = h[(size_t) col * N + i]; ss += v * v; }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) N + eps);
    for (int blk = warp; blk * 32 < N; blk += 8) {
        const int i = blk * 32 + lane;
        const float v = h[(size_t) col * N + i] * scale * gamma[i];
        if (xn) xn[(size_t) col * N + i] = v;
        quant_block(v, blk, col, N, xq, xd);
    }
}

__global__ void conv_quant_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base,
                                  int H, int group, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= H) return;
    const int c = blk * 32 + lane, groups = H / group;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (b - o < 0) continue;
        const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
        acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
    }
    quant_block(acc, blk, b, H, xq, xd);
}

__global__ void __launch_bounds__(1024) conv_rms_quant_kernel(
    const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base,
    float* __restrict__ h, const float* __restrict__ gamma, float* __restrict__ xn, int H, int group,
    float eps, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int b = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int groups = H / group, nb = H / 32;
    __shared__ float red[32];
    float v[3];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int blk = warp + j * 32;
        v[j] = 0.0f;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            float acc = 0.0f;
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                if (b - o < 0) continue;
                const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
            }
            v[j] = h[(size_t) b * H + c] + acc;
            h[(size_t) b * H + c] = v[j];
            ss += v[j] * v[j];
        }
    }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < 32; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) H + eps);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int blk = warp + j * 32;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            const float y = v[j] * scale * gamma[c];
            if (xn) xn[(size_t) b * H + c] = y;
            quant_block(y, blk, b, H, xq, xd);
        }
    }
}

__global__ void swiglu_quant_kernel(const float* __restrict__ gate, const float* __restrict__ up, int I, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= I) return;
    const size_t i = (size_t) b * I + blk * 32 + lane;
    const float g = gate[i];
    quant_block(g / (1.0f + __expf(-g)) * up[i], blk, b, I, xq, xd);
}

__global__ void norm_rope_qk_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ gq, const float* __restrict__ gk,
                                    const float* __restrict__ table, float* __restrict__ qo, float* __restrict__ ko, int q_heads, int k_heads, float eps) {
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const bool isq = hh < q_heads;
    const int h = isq ? hh : hh - q_heads, heads = isq ? q_heads : k_heads;
    const float* in = isq ? q : k;
    const float* gamma = isq ? gq : gk;
    float* out = isq ? qo : ko;
    __shared__ float red[4];
    __shared__ float y[kDf2Hd];
    const float x = in[((size_t) r * heads + h) * kDf2Hd + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) kDf2Hd + eps) * gamma[d];
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    out[((size_t) r * heads + h) * kDf2Hd + d] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
}

__global__ void kv_ring_f16_kernel(const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ gk, const int32_t* __restrict__ pos,
                                   const float* __restrict__ table, __half* __restrict__ kring, __half* __restrict__ vring, int slots, int heads, float eps,
                                   int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[kDf2Hd];
    const float x = kin[((size_t) r * heads + h) * kDf2Hd + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) kDf2Hd + eps) * gk[d];
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * kDf2Hd + d;
    kring[at] = __float2half_rn(d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn);
    vring[at] = __float2half_rn(vin[((size_t) r * heads + h) * kDf2Hd + d]);
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
}

// FP16 Tensor Core (HMMA.1688) attention generalized for `n_kv` KV heads and `gqa` query heads/KV head
constexpr int AS16 = 136;
constexpr int PS16 = 40;
__device__ __forceinline__ void df2_hmma1688(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0, const float (&c)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__global__ void __launch_bounds__(128) attn_part_hmma_kernel(
    const float* __restrict__ q, const __half* __restrict__ kring, const __half* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int n_kv, int gqa, bool causal,
    float* __restrict__ part, const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr) {
    __shared__ __align__(16) __half Qs[32 * AS16];
    __shared__ __align__(16) __half Ks[32 * AS16];
    __shared__ __align__(16) __half Ps[32 * PS16];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int gqa_grp = gqa / 4, kvh = blockIdx.x / gqa_grp, g_off = (blockIdx.x % gqa_grp) * 4;
    const int n_q_heads = n_kv * gqa, kvg = blockIdx.x, n_kvg = gridDim.x;
    const int chunk = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int k_begin = chunk * kDf2Chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * n_kvg + kvg) * 32) * 130;
    if (k_begin >= nkeys) {
        for (int i = tid; i < 32 * 130; i += 128) pbase[i] = (i % 130 == 0) ? -INFINITY : 0.0f;
        return;
    }
    const float scale = rsqrtf((float) kDf2Hd);
    for (int i = tid; i < 32 * kDf2Hd / 4; i += 128) {
        const int a = i / (kDf2Hd / 4), d4 = i % (kDf2Hd / 4);
        const int row = a >> 2, g = a & 3;
        float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * n_q_heads + kvh * gqa + g_off + g) * kDf2Hd + d4 * 4);
        __half2 h2[2] = { __floats2half2_rn(v.x * scale, v.y * scale), __floats2half2_rn(v.z * scale, v.w * scale) };
        *reinterpret_cast<uint2*>(&Qs[a * AS16 + d4 * 4]) = *reinterpret_cast<uint2*>(h2);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }
    float O[2][4][4] = {};
    const int k_end = min(k_begin + kDf2Chunk, nkeys);

    auto fetch = [&](int k0, uint4 (&reg)[4], const __half* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + u * 128, t = i >> 4, d8 = i & 15, k = k0 + t;
            uint4 r = make_uint4(0, 0, 0, 0);
            if (k < nctx) {
                r = *reinterpret_cast<const uint4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * kDf2Hd + d8 * 8);
            } else if (k < nkeys) {
                const float* p = blk + ((size_t) (k - nctx) * n_kv + kvh) * kDf2Hd + d8 * 8;
                float4 va = *reinterpret_cast<const float4*>(p), vb = *reinterpret_cast<const float4*>(p + 4);
                __half2 ha[4] = {__floats2half2_rn(va.x, va.y), __floats2half2_rn(va.z, va.w),
                                 __floats2half2_rn(vb.x, vb.y), __floats2half2_rn(vb.z, vb.w)};
                r = *reinterpret_cast<uint4*>(ha);
            }
            reg[u] = r;
        }
    };
    auto put = [&](const uint4 (&reg)[4]) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = tid + u * 128, t = i >> 4, d8 = i & 15;
            *reinterpret_cast<uint4*>(&Ks[t * AS16 + d8 * 8]) = reg[u];
        }
    };
    uint4 kreg[4], vreg[4];
    fetch(k_begin, kreg, kring, kblk);
    const int q_half = warp >> 1, k_half = warp & 1, gid = lane >> 2, t4 = lane & 3;

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);
        __syncthreads();
        {
            float acc[2][4] = {};
            const int qr0 = q_half * 16 + gid, kr0 = k_half * 16 + gid;
            for (int d = 0; d < kDf2Hd; d += 8) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[qr0 * AS16 + d + t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[(qr0 + 8) * AS16 + d + t4 * 2]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Ks[kr0 * AS16 + d + t4 * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Ks[(kr0 + 8) * AS16 + d + t4 * 2]);
                df2_hmma1688(acc[0], a0, a1, b0, acc[0]);
                df2_hmma1688(acc[1], a0, a1, b1, acc[1]);
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int r0 = q_half * 16 + gid, r1 = r0 + 8;
                const int c0 = k_half * 16 + nt * 8 + t4 * 2, c1 = c0 + 1;
                auto mask_sc = [&](int r, int c, float val) {
                    const int k = k0 + c, row = r >> 2;
                    bool ok = k < nkeys;
                    if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[c];
                    else if (ok && causal) ok = (k - nctx) <= row;
                    Sc[r * 33 + c] = ok ? val : -INFINITY;
                };
                mask_sc(r0, c0, acc[nt][0]); mask_sc(r0, c1, acc[nt][1]);
                mask_sc(r1, c0, acc[nt][2]); mask_sc(r1, c1, acc[nt][3]);
            }
        }
        __syncthreads();
        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, xmov<1>(tmax));
            tmax = fmaxf(tmax, xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                Ps[qi * PS16 + (sub * 8 + u)] = __float2half_rn(p);
                psum += p;
            }
            psum += xmov<1>(psum);
            psum += xmov<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();
        put(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
        __syncthreads();
        {
            const float cr0 = corr_s[gid], cr1 = corr_s[gid + 8];
            const float cr2 = corr_s[16 + gid], cr3 = corr_s[16 + gid + 8];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                O[0][nt][0] *= cr0; O[0][nt][1] *= cr0; O[0][nt][2] *= cr1; O[0][nt][3] *= cr1;
                O[1][nt][0] *= cr2; O[1][nt][1] *= cr2; O[1][nt][2] *= cr3; O[1][nt][3] *= cr3;
            }
            const int d0 = warp * 32;
            for (int tk = 0; tk < 32; tk += 8) {
                uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&Ps[gid * PS16 + tk + t4 * 2]);
                uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&Ps[(gid + 8) * PS16 + tk + t4 * 2]);
                uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&Ps[(16 + gid) * PS16 + tk + t4 * 2]);
                uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&Ps[(16 + gid + 8) * PS16 + tk + t4 * 2]);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int dc = d0 + nt * 8 + gid;
                    const __half2 b2 = make_half2(Ks[(tk + t4 * 2) * AS16 + dc], Ks[(tk + t4 * 2 + 1) * AS16 + dc]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&b2);
                    df2_hmma1688(O[0][nt], a0_0, a1_0, b0, O[0][nt]);
                    df2_hmma1688(O[1][nt], a0_1, a1_1, b0, O[1][nt]);
                }
            }
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
    const int d0 = warp * 32;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = mt * 16 + gid, r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int dc = d0 + nt * 8 + t4 * 2;
            *reinterpret_cast<float2*>(&pbase[r0 * 130 + 2 + dc]) = make_float2(O[mt][nt][0], O[mt][nt][1]);
            *reinterpret_cast<float2*>(&pbase[r1 * 130 + 2 + dc]) = make_float2(O[mt][nt][2], O[mt][nt][3]);
        }
    }
}

__global__ void attn_merge_kernel(const float* __restrict__ part, int n_kvg, int n_q_heads, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int a = blockIdx.x;
    const int kvg = a >> 5, qi = a & 31, d = threadIdx.x;
    float M = -INFINITY;
    for (int c = 0; c < kDf2MaxChunks; ++c) M = fmaxf(M, part[(((size_t) c * n_kvg + kvg) * 32 + qi) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < kDf2MaxChunks; ++c) {
        const float* p = part + (((size_t) c * n_kvg + kvg) * 32 + qi) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const int row = qi >> 2, g = qi & 3;
    quant_block(L > 0.0f ? o / L : 0.0f, (kvg * 4 + g) * (kDf2Hd / 32) + (d >> 5), row, n_q_heads * kDf2Hd, xq, xd);
}

struct Df2Mat { const void* w; float* y; int n_out; bool q4 = false; };
struct Df2Seg { const int8_t* q; const __half* d; float* y; int n_out; int row0; };
struct Df2Segs { Df2Seg s[3]; int n; };

__device__ __forceinline__ Df2Seg df2_pick(const Df2Segs& segs, int row_g) {
    Df2Seg sg = segs.s[0];
    if (segs.n > 1 && row_g >= segs.s[1].row0) sg = segs.s[1];
    if (segs.n > 2 && row_g >= segs.s[2].row0) sg = segs.s[2];
    return sg;
}

template <int R, typename SegT>
__device__ __forceinline__ void df2_reduce_store_cols(float (&acc)[R][8], int lane, int ncols, const SegT& sg, int row_base) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c >= ncols) break;
        float vr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vr[r] = acc[r][c];
        const float sum = tsum<R>(vr, lane);
        const int r_out = tsum_token<R>(lane);
        if (lane == tsum_lane<R>(r_out)) sg.y[(size_t) c * sg.n_out + row_base + r_out] = sum;
    }
}

template <int WARPS, int R, int UNR>
__global__ void __launch_bounds__(WARPS * 32) gemm_rows_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols) {
    constexpr int SUBS = 8 / R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const int4* wq = reinterpret_cast<const int4*>(sg.q + (size_t) row0 * n_in) + lane + sub * R * 32;
    const __half* wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8] = {};
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            w[r] = wq[(size_t) st * 256 + r * 32];
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        float xs[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = __dp4a(w[r].x, x.x, 0);
                isum = __dp4a(w[r].y, x.y, isum);
                isum = __dp4a(w[r].z, x.z, isum);
                isum = __dp4a(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) isum, acc[r][c]);
            }
        }
    }
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
}

template <int WARPS, int R, int UNR>
__global__ void __launch_bounds__(WARPS * 32) gemm4_rows_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols) {
    constexpr int SUBS = 8 / R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const uint2* wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane + sub * R * 32;
    const __half* wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8] = {};
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 raw = wq[(size_t) st * 256 + r * 32];
            w[r] = make_int4((int) (raw.x & 0x0F0F0F0Fu), (int) ((raw.x >> 4) & 0x0F0F0F0Fu),
                             (int) (raw.y & 0x0F0F0F0Fu), (int) ((raw.y >> 4) & 0x0F0F0F0Fu));
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        float xs[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
            int xsum = __dp4a(0x01010101, x.x, 0);
            xsum = __dp4a(0x01010101, x.y, xsum);
            xsum = __dp4a(0x01010101, x.z, xsum);
            xsum = __dp4a(0x01010101, x.w, xsum);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = __dp4a(w[r].x, x.x, 0);
                isum = __dp4a(w[r].y, x.y, isum);
                isum = __dp4a(w[r].z, x.z, isum);
                isum = __dp4a(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) (isum - 8 * xsum), acc[r][c]);
            }
        }
    }
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
}

__global__ void q8_tile_kernel(const uint8_t* __restrict__ blocks, int8_t* __restrict__ qs, __half* __restrict__ dpl, int n_in, int64_t count) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g = row / 8;
    const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;
    const uint8_t* src = blocks + b * 34;
    const uint16_t dh = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
    dpl[(g * 8 * nb) + (int64_t) st * 128 + r * 16 + bi] = __ushort_as_half(dh);
    int8_t* o = qs + g * 8 * n_in + (int64_t) st * 4096 + r * 512 + bi * 32;
    for (int i = 0; i < 32; ++i) o[i] = (int8_t) src[2 + i];
}

__global__ void q4_tile_kernel(const uint8_t* __restrict__ blocks, uint8_t* __restrict__ qs, __half* __restrict__ dpl, int n_in, int64_t count) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g = row / 8;
    const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;
    const uint8_t* src = blocks + b * 18;
    const uint16_t dh = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
    dpl[(g * 8 * nb) + (int64_t) st * 128 + r * 16 + bi] = __ushort_as_half(dh);
    for (int half = 0; half < 2; ++half) {
        uint32_t wd[2];
        for (int w = 0; w < 2; ++w) {
            uint32_t v = 0;
            for (int p = 0; p < 4; ++p) {
                const uint8_t b_lo = src[2 + w * 8 + p], b_hi = src[2 + w * 8 + 4 + p];
                const uint32_t q_lo = half == 0 ? (b_lo & 15u) : (b_lo >> 4), q_hi = half == 0 ? (b_hi & 15u) : (b_hi >> 4);
                v |= (q_lo | (q_hi << 4)) << (p * 8);
            }
            wd[w] = v;
        }
        uint8_t* o = qs + g * 8 * (n_in / 2) + (int64_t) st * 2048 + r * 256 + (bi * 2 + half) * 8;
        *reinterpret_cast<uint2*>(o) = make_uint2(wd[0], wd[1]);
    }
}

constexpr int TK_CHUNK_MAX = 4096;
__device__ __forceinline__ bool better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

__global__ void topk_part_kernel(const float* __restrict__ logits, int n, float* __restrict__ cval, int32_t* __restrict__ cidx) {
    __shared__ float vals[TK_CHUNK_MAX];
    __shared__ float wv[8];
    __shared__ int wi[8];
    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);
    for (int i = tid; i < cs; i += 256) vals[i] = (c0 + i < c1) ? logits[(size_t) row * n + c0 + i] : -INFINITY;
    __syncthreads();
    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int i = tid; i < cs; i += 256)
            if (better(vals[i], i, bv, bi)) { bv = vals[i]; bi = i; }
        df2_topk_step<16>(bv, bi);
        df2_topk_step<8>(bv, bi);
        df2_topk_step<4>(bv, bi);
        df2_topk_step<2>(bv, bi);
        df2_topk_step<1>(bv, bi);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; }
            const size_t o = ((size_t) row * kDf2TopBlocks + blk) * kDf2TopK + k;
            cval[o] = v;
            cidx[o] = v == -INFINITY ? -1 : c0 + ix;
            if (v != -INFINITY) vals[ix] = -INFINITY;
        }
        __syncthreads();
    }
}

__global__ void topk_merge_kernel(const float* __restrict__ cval, const int32_t* __restrict__ cidx, const int32_t* __restrict__ idx_map,
                                  float* __restrict__ val, int32_t* __restrict__ tok) {
    constexpr int NC = kDf2TopBlocks * kDf2TopK;
    __shared__ float sv[NC];
    __shared__ int si[NC];
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int i = tid; i < NC; i += 256) { sv[i] = cval[(size_t) row * NC + i]; si[i] = cidx[(size_t) row * NC + i]; }
    __syncthreads();
    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bp = -1;
        for (int i = tid; i < NC; i += 256)
            if (si[i] >= 0 && better(sv[i], si[i], bv, bi)) { bv = sv[i]; bi = si[i]; bp = i; }
        df2_topk_step3<16>(bv, bi, bp);
        df2_topk_step3<8>(bv, bi, bp);
        df2_topk_step3<4>(bv, bi, bp);
        df2_topk_step3<2>(bv, bi, bp);
        df2_topk_step3<1>(bv, bi, bp);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
            if (p >= 0) si[p] = -1;
            val[row * kDf2TopK + k] = v;
            tok[row * kDf2TopK + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float q4row_at(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t) (i >> 5) * 18;
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
    const int j = i & 31, byte = blk[2 + (j & 15)];
    return (float) ((j < 16 ? (byte & 15) : (byte >> 4)) - 8) * d;
}

__device__ __forceinline__ float q8row_at(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t) (i >> 5) * 34;
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
    return (float) (int8_t) blk[2 + (i & 31)] * d;
}

// cb_type: 0=bf16, 1=q4_0, 2=q8_0
template <int CB_TYPE>
__global__ void select_kernel(const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
                              const uint8_t* __restrict__ pred_cb, const uint8_t* __restrict__ succ_cb, int rank, int rows,
                              const int32_t* __restrict__ anchor_tok, int32_t* __restrict__ out_tok, float* __restrict__ out_prob) {
    __shared__ float vp[256];
    __shared__ float sc[kDf2TopK];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid == 0) prev = *anchor_tok;
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        float pv;
        if constexpr (CB_TYPE == 1) pv = q4row_at(pred_cb + (size_t) prev * (rank / 32 * 18), tid);
        else if constexpr (CB_TYPE == 2) pv = q8row_at(pred_cb + (size_t) prev * (rank / 32 * 34), tid);
        else pv = bf16f(reinterpret_cast<const uint16_t*>(pred_cb)[(size_t) prev * rank + tid]);
        vp[tid] = pv * hp[(size_t) i * rank + tid];
        __syncthreads();
        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const int t = tok[i * kDf2TopK + j];
            float acc = 0.0f;
            if constexpr (CB_TYPE == 1) {
                const uint8_t* row = succ_cb + (size_t) t * (rank / 32 * 18);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
            } else if constexpr (CB_TYPE == 2) {
                const uint8_t* row = succ_cb + (size_t) t * (rank / 32 * 34);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc = fmaf(q8row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
            } else {
                const uint16_t* s16 = reinterpret_cast<const uint16_t*>(succ_cb);
                const uint4 raw = *reinterpret_cast<const uint4*>(s16 + (size_t) t * rank + lane * 8);
                const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                    acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                }
            }
            acc = df2_wave_sum(acc);
            if (lane == 0) sc[j] = unary[i * kDf2TopK + j] + acc;
        }
        __syncthreads();
        if (tid == 0) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kDf2TopK; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < kDf2TopK; ++j) z += __expf(sc[j] - bv);
            out_tok[i] = tok[i * kDf2TopK + bj];
            out_prob[i] = 1.0f / z;
            prev = out_tok[i];
        }
        __syncthreads();
    }
}

}  // namespace

inline void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int n, void* st) {
    copy_i32_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) st>>>(dst, src, n);
    check("copy_i32");
}
inline void df2_init_h_q8(const uint8_t* anchor_q8, const float* mask_emb, float* h, int N, int rows, void* st) {
    init_h_q8_kernel<<<dim3((N + 255) / 256, rows), 256, 0, (cudaStream_t) st>>>(anchor_q8, mask_emb, h, N, rows);
    check("init_h_q8");
}
inline void copy_tap(const float* src, int src_stride, float* dst, int dst_stride, int rows, int N, void* st) {
    copy_tap_kernel<<<dim3((N + 255) / 256, rows), 256, 0, (cudaStream_t) st>>>(src, src_stride, dst, dst_stride, rows, N);
    check("copy_tap");
}
inline void df2_iota_pos(int32_t* pos, int32_t pos0, int rows, void* st) {
    if (rows <= 0) return;
    iota_pos_kernel<<<(rows + 255) / 256, 256, 0, (cudaStream_t) st>>>(pos, pos0, rows);
    check("iota_pos");
}
inline void df2_rope_inv(float theta, double* inv, void* st) {
    rope_inv_kernel<<<1, 64, 0, (cudaStream_t) st>>>(theta, inv);
    check("rope_inv");
}
inline void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* st) {
    rope_table_inv_kernel<<<rows, 64, 0, (cudaStream_t) st>>>(pos, rows, inv, table);
    check("rope_table_inv");
}
inline void df2_q8_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* st) {
    q8_tile_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) st>>>(
        static_cast<const uint8_t*>(blocks), static_cast<int8_t*>(qs), static_cast<__half*>(dpl), n_in, count);
    check("q8_tile");
}
inline void df2_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* st) {
    q4_tile_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) st>>>(
        static_cast<const uint8_t*>(blocks), static_cast<uint8_t*>(qs), static_cast<__half*>(dpl), n_in, count);
    check("q4_tile");
}
inline void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* st) {
    quant_rows_kernel<<<dim3((K / 32 + 7) / 8, ncols), 256, 0, (cudaStream_t) st>>>(x, K, static_cast<int8_t*>(xq), xd);
    check("quant_rows");
}
inline void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* st) {
    rms_quant_kernel<<<rows, 256, 0, (cudaStream_t) st>>>(h, gamma, xn, N, eps, static_cast<int8_t*>(xq), xd);
    check("rms_quant");
}
inline void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* st) {
    conv_quant_kernel<<<dim3((H / 32 + 7) / 8, rows), 256, 0, (cudaStream_t) st>>>(x, dyn, dyn_stride, base, H, group, static_cast<int8_t*>(xq), xd);
    check("conv_quant");
}
inline void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn,
                               int rows, int H, int group, float eps, void* xq, float* xd, void* st) {
    conv_rms_quant_kernel<<<rows, 1024, 0, (cudaStream_t) st>>>(x, dyn, dyn_stride, base, h, gamma, xn, H, group, eps, static_cast<int8_t*>(xq), xd);
    check("conv_rms_quant");
}
inline void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* st) {
    swiglu_quant_kernel<<<dim3((I / 32 + 7) / 8, rows), 256, 0, (cudaStream_t) st>>>(gate, up, I, static_cast<int8_t*>(xq), xd);
    check("swiglu_quant");
}
inline void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table,
                             float* qo, float* ko, int rows, int q_heads, int k_heads, float eps, void* st) {
    norm_rope_qk_kernel<<<dim3(rows, q_heads + k_heads), kDf2Hd, 0, (cudaStream_t) st>>>(q, k, gq, gk, table, qo, ko, q_heads, k_heads, eps);
    check("norm_rope_qk");
}
inline void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                        void* kring, void* vring, int slots, int rows, int heads, float eps, void* st,
                        int64_t* tag, const int32_t* epoch) {
    kv_ring_f16_kernel<<<dim3(rows, heads), kDf2Hd, 0, (cudaStream_t) st>>>(
        kin, vin, gk, pos, table, static_cast<__half*>(kring), static_cast<__half*>(vring), slots, heads, eps, tag, epoch);
    check("kv_ring");
}
inline void df2_attention(const float* q, const void* kring, const void* vring, const float* kblk, const float* vblk,
                          const int32_t* anchor_pos, int ring_slots, int window, int n_kv, int gqa, bool causal,
                          float* part, void* xq, float* xd, void* st, const int64_t* tag, const int32_t* epoch) {
    const int n_kvg = n_kv * (gqa / 4);
    attn_part_hmma_kernel<<<dim3(n_kvg, kDf2MaxChunks), 128, 0, (cudaStream_t) st>>>(
        q, static_cast<const __half*>(kring), static_cast<const __half*>(vring),
        kblk, vblk, anchor_pos, ring_slots, window, n_kv, gqa, causal, part, tag, epoch);
    check("attn_part");
    attn_merge_kernel<<<n_kvg * 32, kDf2Hd, 0, (cudaStream_t) st>>>(part, n_kvg, n_kv * gqa, static_cast<int8_t*>(xq), xd);
    check("attn_merge");
}
inline void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* st) {
    Df2Segs segs{};
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        const int8_t* q = static_cast<const int8_t*>(mats[i].w);
        segs.s[i] = Df2Seg{q, reinterpret_cast<const __half*>(q + (size_t) mats[i].n_out * n_in / (mats[i].q4 ? 2 : 1)), mats[i].y, mats[i].n_out, rows};
        rows += mats[i].n_out;
    }
    segs.n = n;
    const int8_t* xqp = static_cast<const int8_t*>(xq);
    cudaStream_t s = (cudaStream_t) st;
    if (ncols > 8) {
        const int nb = n_in / 32;
        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int nc = (ncols - c0 < 8) ? (ncols - c0) : 8;
            Df2Mat sub[3];
            for (int i = 0; i < n; ++i) { sub[i] = mats[i]; sub[i].y = mats[i].y + (size_t) c0 * (size_t) mats[i].n_out; }
            df2_gemm(sub, n, xqp + (size_t) c0 * (size_t) n_in, xd + (size_t) c0 * (size_t) nb, n_in, nc, st);
        }
        return;
    }
    if (mats[0].q4) {
        // 32-thread blocks (W=1) with R=2/R=4 rows per warp: the same per-row column sum order (bit-exact), but
        // more rows share each activation load and the smaller block lets more blocks overlap per SM.
        if (rows <= 640 && (rows % 32) == 0)
            gemm4_rows_kernel<1, 2, 4><<<(rows / 8) * 4, 32, 0, s>>>(segs, xqp, xd, n_in, ncols);
        else
            gemm4_rows_kernel<1, 4, 1><<<(rows / 8) * 2, 32, 0, s>>>(segs, xqp, xd, n_in, ncols);
        check("gemm4");
    } else {
        if (rows <= 1024 && (rows % 32) == 0)
            gemm_rows_kernel<4, 1, 4><<<(rows / 8) * 8 / 4, 128, 0, s>>>(segs, xqp, xd, n_in, ncols);
        else
            gemm_rows_kernel<2, 2, 2><<<(rows / 8) * 4 / 2, 64, 0, s>>>(segs, xqp, xd, n_in, ncols);
        check("gemm8");
    }
}
inline void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* st) {
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    topk_part_kernel<<<dim3(rows, kDf2TopBlocks), 256, 0, (cudaStream_t) st>>>(logits, n, cval, cidx);
    check("topk_part");
    topk_merge_kernel<<<rows, 256, 0, (cudaStream_t) st>>>(cval, cidx, idx_map, val, tok);
    check("topk_merge");
}
inline void df2_select(const float* hp, const float* unary, const int32_t* tok, const void* pred_cb, const void* succ_cb,
                       int rank, int rows, const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* st, int cb_type) {
    if (cb_type == 1) select_kernel<1><<<1, 256, 0, (cudaStream_t) st>>>(hp, unary, tok, static_cast<const uint8_t*>(pred_cb), static_cast<const uint8_t*>(succ_cb), rank, rows, anchor_tok, out_tok, out_prob);
    else if (cb_type == 2) select_kernel<2><<<1, 256, 0, (cudaStream_t) st>>>(hp, unary, tok, static_cast<const uint8_t*>(pred_cb), static_cast<const uint8_t*>(succ_cb), rank, rows, anchor_tok, out_tok, out_prob);
    else select_kernel<0><<<1, 256, 0, (cudaStream_t) st>>>(hp, unary, tok, static_cast<const uint8_t*>(pred_cb), static_cast<const uint8_t*>(succ_cb), rank, rows, anchor_tok, out_tok, out_prob);
    check("select");
}

}  // namespace fnx::df2k
