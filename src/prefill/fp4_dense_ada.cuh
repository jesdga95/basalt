// src/prefill/fp4_dense_ada.cuh - the W4A4 products on sm_89, in int8: an E2M1 code doubled is an integer of at most 12, so
// a group of 16 products sums exactly on the int8 tensor cores, and the
// group's two E4M3 scales multiply its sum once, in fp32.
#pragma once

// A SwiGLU's output quantized as quantize_static quantizes it: codes [tokens][rows / 2], scales in token tiles, gs[t] = *g.
struct AdaQuant {
    uint8_t* codes = nullptr;
    uint8_t* scales = nullptr;
    float* gs = nullptr;
    const float* g = nullptr;
};

constexpr int kAdaMT = 2;          // 16-token fragments a warp
constexpr int kAdaThreads = 256;

struct AdaParams {
    AdaQuant q;
    const uint8_t* w0;
    const uint8_t* w1;
    const float* ws0;
    const float* ws1;
    const uint8_t* act;
    const float* gs;
    void* dst;
    float* amax;
    int64_t ld;
    int rows, K, tokens, tok_tiles;
};

__device__ __forceinline__ uint32_t ada_ue4m3_f16x2(uint32_t sb) {
    uint32_t d;
    asm("{ .reg .b32 r, z; .reg .b16 t; prmt.b32 r, %1, 0, 0x4400; cvt.u16.u32 t, r; cvt.rn.f16x2.e4m3x2 %0, t;"
        " and.b32 %0, %0, 0x7FFF7FFF; mov.b32 z, 0; max.f16x2 %0, %0, z; }" : "=r"(d) : "r"(sb));
    return d;
}
// an E4M3 scale byte as fp32 (NaN and the sign bit as the block-scaled cores read a UE4M3: never in a pack)
__device__ __forceinline__ float ada_scale(uint32_t sb) {
    const uint32_t h = ada_ue4m3_f16x2(sb);
    return __low2float(*reinterpret_cast<const __half2*>(&h));
}
// four E2M1 codes (the low 16 bits) as four int8, each twice its value
__device__ __forceinline__ uint32_t ada_codes_i8(uint32_t v) {
    const uint32_t m = v & 0x7777u, neg = __byte_perm(0u, 0xffffffffu, (v >> 1) & 0x4444u);
    return (__byte_perm(0x03020100u, 0x0C080604u, m) & ~neg) | (__byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, m) & neg);
}
// 16-byte piece `ks` of a 128-byte row: 8 rows' pieces of one ks fall in 8 different 16-byte banks
__device__ __forceinline__ int ada_at(int row, int ks) { return row * 128 + ((ks ^ (row & 7)) << 4); }
// A's 16 x 16 times B's 16 x 8, the sums as floats kBias + sum (the integer is added to the bits of a float whose ulp is 1)
constexpr float kAdaBias = 12582912.0f;
__device__ __forceinline__ void ada_mma_i8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    int r[4];
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a0), "r"(a1), "r"(b), "r"(0x4B400000));
#pragma unroll
    for (int j = 0; j < 4; ++j) c[j] = __int_as_float(r[j]);
}

// F32: SwiGLU's output in fp32, or NVFP4 with p.q
template <bool SWIGLU, bool ADD, bool BF = false, bool F32 = false>
__global__ void __launch_bounds__(kAdaThreads, 1) fp4_dense_ada_kernel(const __grid_constant__ AdaParams p) {
    // a block: 128 tokens x 128 weight rows (SwiGLU: 64 gate rows and the same 64 up rows), 8 warps of 32 tokens x 64 rows.
    // A stage is 128 values of every row; each thread unpacks 64 values of one token and of one weight row, whose bytes
    // it asked for a stage ahead.
    constexpr int kAdaBT = 128, kAdaBR = SWIGLU ? 64 : 128, kAdaBK = 128, kFrag = 8;
    __shared__ __align__(128) uint8_t a_smem[kAdaBT * 128];   // a stage as int8
    __shared__ __align__(128) uint8_t b_smem[128 * 128];
    __shared__ __align__(16) float a_sc[8][128], b_sc[8][128];   // its groups' scales

    const int tok_tile = (int) blockIdx.x % p.tok_tiles;
    const int row_begin = ((int) blockIdx.x / p.tok_tiles) * kAdaBR;
    const int token_begin = tok_tile * kAdaBT;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wtk = warp >> 1, wrw = warp & 1;

    const uint8_t* const a_scales = p.act + (size_t) p.tokens * (size_t) (p.K / 2);
    const uint8_t* const w_scales[2] = {p.w0 + (size_t) p.rows * (size_t) (p.K / 2),
                                        SWIGLU ? p.w1 + (size_t) p.rows * (size_t) (p.K / 2) : nullptr};

    float acc[kAdaMT][kFrag][4] = {};
    const int g8 = lane >> 2, quad = lane & 3;

    // (a quantized SwiGLU's tiles past the tokens only write zero scales)
    const int k_end = token_begin < p.tokens ? p.K : 0;
    // a thread's share of a stage: 64 values of a row (32 bytes of codes, their 4 scale bytes side by side) of each side
    struct Piece {
        uint4 c[2];
        uint32_t s;
    } ap_, bp_;
    const auto load = [&](int k0) {
        const int r = tid >> 1, k = k0 + (tid & 1) * 64, g = k >> 4;
        const int t = token_begin + r;
        ap_ = Piece{};
        if (t < p.tokens) {
            const uint4* c = reinterpret_cast<const uint4*>(p.act + (size_t) t * (p.K / 2) + k / 2);
            ap_.c[0] = c[0];
            ap_.c[1] = c[1];
            ap_.s = *reinterpret_cast<const uint32_t*>(
                a_scales + ((size_t) (t / 256) * (p.K / 256) + (g / 16)) * 4096 + (t % 256) * 16 + (g & 15));
        }
        const int up = SWIGLU ? r >> 6 : 0, wr = row_begin + (SWIGLU ? r & 63 : r);
        const uint4* c = reinterpret_cast<const uint4*>((up ? p.w1 : p.w0) + (size_t) wr * (p.K / 2) + k / 2);
        bp_.c[0] = c[0];
        bp_.c[1] = c[1];
        bp_.s = *reinterpret_cast<const uint32_t*>(w_scales[up] + basalt::kernels::nvfp4p::scale_index(wr, g, p.K));
    };
    const auto unpack = [&] {
        const auto put = [&](const Piece& q, uint8_t* sm, float (*sc)[128], int r, int half) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 c = q.c[j >> 1];
                const uint32_t x = j & 1 ? c.z : c.x, y = j & 1 ? c.w : c.y;
                *reinterpret_cast<uint4*>(sm + ada_at(r, half * 4 + j)) =
                    make_uint4(ada_codes_i8(x), ada_codes_i8(x >> 16), ada_codes_i8(y), ada_codes_i8(y >> 16));
                sc[half * 4 + j][r] = ada_scale((q.s >> (8 * j)) & 0xffu);
            }
        };
        const int r = tid >> 1;
        put(ap_, a_smem, a_sc, r, tid & 1);
        put(bp_, b_smem, b_sc, r, tid & 1);
    };
    if (k_end) load(0);
    for (int k0 = 0; k0 < k_end; k0 += kAdaBK) {
        unpack();
        if (k0 + kAdaBK < k_end) load(k0 + kAdaBK);
        __syncthreads();
#pragma unroll 4
        for (int ks = 0; ks < 8; ++ks) {
            // the fragments start on rows of a multiple of 8, so a thread's piece of a row is one offset for all of them
            const int at = ada_at(g8, ks) + quad * 4;
            const uint8_t* const ap = a_smem + wtk * (16 * kAdaMT) * 128 + at;
            const uint8_t* const bp = b_smem + wrw * (SWIGLU ? 32 : 64) * 128 + at;
            const float* const asp = a_sc[ks] + wtk * (16 * kAdaMT) + g8;
            const float* const bsp = b_sc[ks] + wrw * (SWIGLU ? 32 : 64) + 2 * quad;
            uint32_t af[kAdaMT][2];
            float sa[kAdaMT][2];
#pragma unroll
            for (int mt = 0; mt < kAdaMT; ++mt)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    af[mt][h] = *reinterpret_cast<const uint32_t*>(ap + (mt * 16 + h * 8) * 128);
                    sa[mt][h] = asp[mt * 16 + h * 8];
                }
#pragma unroll
            for (int mn = 0; mn < kFrag; ++mn) {   // SwiGLU: gate fragments 0-3, up fragments 4-7 of the same 32 outputs
                const int row = SWIGLU ? (mn >> 2) * 64 + (mn & 3) * 8 : mn * 8;
                const uint32_t bf = *reinterpret_cast<const uint32_t*>(bp + row * 128);
                const float2 sb = *reinterpret_cast<const float2*>(bsp + row);
#pragma unroll
                for (int mt = 0; mt < kAdaMT; ++mt) {
                    float c[4];
                    ada_mma_i8(c, af[mt][0], af[mt][1], bf);
#pragma unroll
                    for (int j = 0; j < 4; ++j)   // (the group's sum and its first scaling are exact)
                        acc[mt][mn][j] = fmaf((c[j] - kAdaBias) * (j & 1 ? sb.y : sb.x), sa[mt][j >> 1], acc[mt][mn][j]);
                }
            }
        }
        __syncthreads();
    }

    const float s0 = *p.ws0 * 0.25f;   // both sides' codes are doubled
    const float s1 = SWIGLU ? *p.ws1 * 0.25f : 0.0f;
#pragma unroll
    for (int mm = 0; mm < kAdaMT; ++mm)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = token_begin + wtk * (16 * kAdaMT) + mm * 16 + (lane >> 2) + 8 * h;
            const bool live = t < p.tokens;
            if (!live && !(SWIGLU && F32 && p.q.codes)) continue;   // a quantized SwiGLU's groups shuffle over the whole warp
            const float g = live ? p.gs[t] : 0.0f;
            const int r0 = row_begin + wrw * (SWIGLU ? 32 : 64) + 2 * (lane & 3);
            if constexpr (SWIGLU && F32) {
                const float ag = __fmul_rn(g, s0), au = __fmul_rn(g, s1);
                float v[4][2];
#pragma unroll
                for (int f = 0; f < 4; ++f)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float gg = __fmul_rn(acc[mm][f][2 * h + e], ag), uu = __fmul_rn(acc[mm][f + 4][2 * h + e], au);
                        v[f][e] = live ? __fmul_rn(kernels::silu_quotient(gg), uu) : 0.0f;
                    }
                if (!p.q.codes) {
                    float* const out = static_cast<float*>(p.dst) + (int64_t) t * p.ld + r0;
#pragma unroll
                    for (int f = 0; f < 4; ++f) *reinterpret_cast<float2*>(out + 8 * f) = make_float2(v[f][0], v[f][1]);
                    continue;
                }
                // quantize_static's arithmetic on the warp's two groups of 16 outputs (fragments 0-1 and 2-3), as the
                // block-scaled kernel does it: lane & 3 holds codes bytes (lane & 3) and 4 + (lane & 3) of a group
                const float qg = *p.q.g, raw_inv_g = qg > 0.0f ? 1.0f / qg : 0.0f, inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
#pragma unroll
                for (int grp = 0; grp < 2; ++grp) {
                    float m = 0.0f;
#pragma unroll
                    for (int f = 2 * grp; f < 2 * grp + 2; ++f) m = fmaxf(m, fmaxf(fabsf(v[f][0]), fabsf(v[f][1])));
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                    const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                    const float sd_g = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3))) * qg;
                    const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f, inv = isfinite(raw_inv) ? raw_inv : 0.0f;
                    uint32_t w[2];
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        w[k] = e2m1_pair(v[2 * grp + k][0] * inv, v[2 * grp + k][1] * inv) << (8 * (lane & 3));
                        w[k] |= __shfl_xor_sync(0xffffffffu, w[k], 1);
                        w[k] |= __shfl_xor_sync(0xffffffffu, w[k], 2);
                    }
                    const int b = (row_begin + wrw * 32) / 16 + grp;   // the group's index in the row
                    if ((lane & 3) == grp) {
                        if (live) *reinterpret_cast<uint2*>(p.q.codes + (int64_t) t * (p.rows / 2) + 8 * b) = make_uint2(w[0], w[1]);
                        p.q.scales[((int64_t) (t / kBT) * (p.rows / 256) + b / 16) * kScaleTileBytes + (t % kBT) * 16 + (b & 15)] =
                            (uint8_t) sb;
                    }
                }
                if (live && row_begin == 0 && wrw == 0 && (lane & 3) == 0) p.q.gs[t] = qg;
            } else if constexpr (SWIGLU) {
                const float ag = __fmul_rn(g, s0), au = __fmul_rn(g, s1);
                __nv_bfloat16* const out = static_cast<__nv_bfloat16*>(p.dst) + (int64_t) t * p.ld + r0;
                float m = 0.0f;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const float gg0 = __fmul_rn(acc[mm][f][2 * h], ag);
                    const float uu0 = __fmul_rn(acc[mm][f + 4][2 * h], au);
                    const float gg1 = __fmul_rn(acc[mm][f][2 * h + 1], ag);
                    const float uu1 = __fmul_rn(acc[mm][f + 4][2 * h + 1], au);
                    const float v0 = __fmul_rn(kernels::silu_quotient(gg0), uu0);
                    const float v1 = __fmul_rn(kernels::silu_quotient(gg1), uu1);
                    const __nv_bfloat162 hv = __floats2bfloat162_rn(v0, v1);
                    m = fmaxf(m, fmaxf(fabsf(__low2float(hv)), fabsf(__high2float(hv))));
                    *reinterpret_cast<__nv_bfloat162*>(out + 8 * f) = hv;
                }
                if (p.amax) {
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                    if ((lane & 3) == 0) atomicMax(reinterpret_cast<int*>(p.amax + t), __float_as_int(m));
                }
            } else if constexpr (BF) {
                const float alpha = __fmul_rn(g, s0);
                __nv_bfloat16* const out = static_cast<__nv_bfloat16*>(p.dst) + (int64_t) t * p.ld + r0;
#pragma unroll
                for (int f = 0; f < kFrag; ++f) {
                    float2 v = make_float2(__fmul_rn(acc[mm][f][2 * h], alpha),
                                           __fmul_rn(acc[mm][f][2 * h + 1], alpha));
                    if constexpr (ADD) {
                        const float2 res = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(out + 8 * f));
                        v = make_float2(__fadd_rn(res.x, v.x), __fadd_rn(res.y, v.y));
                    }
                    *reinterpret_cast<__nv_bfloat162*>(out + 8 * f) = __floats2bfloat162_rn(v.x, v.y);
                }
            } else {
                const float alpha = __fmul_rn(g, s0);
                float* const out = static_cast<float*>(p.dst) + (int64_t) t * p.ld + r0;
#pragma unroll
                for (int f = 0; f < kFrag; ++f) {
                    float2 v = make_float2(__fmul_rn(acc[mm][f][2 * h], alpha),
                                           __fmul_rn(acc[mm][f][2 * h + 1], alpha));
                    if constexpr (ADD) {
                        const float2 res = __ldcg(reinterpret_cast<const float2*>(out + 8 * f));
                        v = make_float2(__fadd_rn(res.x, v.x), __fadd_rn(res.y, v.y));
                    }
                    *reinterpret_cast<float2*>(out + 8 * f) = v;
                }
            }
        }
}

template <bool SWIGLU, bool ADD, bool BF = false, bool F32 = false>
void launch_ada(const void* w0, const void* w1, const float* ws0, const float* ws1, int64_t rows, int64_t K,
                const void* act, const float* gs, int64_t tokens, void* dst, int64_t ld, float* amax, cudaStream_t s,
                const AdaQuant& q = {}) {
    AdaParams p{};
    p.q = q;
    p.w0 = static_cast<const uint8_t*>(w0);
    p.w1 = static_cast<const uint8_t*>(w1);
    p.ws0 = ws0;
    p.ws1 = ws1;
    p.act = static_cast<const uint8_t*>(act);
    p.gs = gs;
    p.dst = dst;
    p.amax = amax;
    p.ld = ld;
    p.rows = (int) rows;
    p.K = (int) K;
    p.tokens = (int) tokens;
    p.tok_tiles = (int) ((q.codes ? padded(tokens) : tokens + 127) / 128);   // quantized: the padding's scales too
    const int row_tiles = (int) (rows / (SWIGLU ? 64 : 128));
    fp4_dense_ada_kernel<SWIGLU, ADD, BF, F32><<<(unsigned) (row_tiles * p.tok_tiles), kAdaThreads, 0, s>>>(p);
    ck(cudaGetLastError(), "product");
}
