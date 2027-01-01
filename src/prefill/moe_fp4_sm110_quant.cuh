// Device helpers and activation-quantize kernels for the sm_110 NVFP4 MoE prefill
// (moe_fp4_sm110.cu). Included inside its anonymous namespace.
#pragma once

__device__ __forceinline__ float e2m1_value(unsigned c) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (c & 8u) ? -kMag[c & 7u] : kMag[c & 7u];
}
__device__ __forceinline__ float ue4m3_to_float(unsigned b) {
    b &= 0x7Fu;
    const int e = (int)(b >> 3) & 15, m = (int)(b & 7u);
    if (e == 15 && m == 7) return 0.0f;
    return e == 0 ? std::ldexp(m / 8.0f, -6) : std::ldexp(1.0f + m / 8.0f, e - 7);
}
// Round to nearest even onto the E2M1 grid, saturating at 6; a negative zero keeps its sign.
__device__ __forceinline__ unsigned e2m1_round_code(float v) {
    if (std::isnan(v)) return 0x7u;
    const bool neg = std::signbit(v);
    const float a = std::fabs(v);
    unsigned code;
    // ties go to the even code: 0.25->0, 0.75->2, 1.25->2, 1.75->4, 2.5->4, 3.5->6, 5.0->6
    if (a > 5.0f) code = 7u;
    else if (a >= 3.5f) code = 6u;
    else if (a > 2.5f) code = 5u;
    else if (a >= 1.75f) code = 4u;
    else if (a > 1.25f) code = 3u;
    else if (a >= 0.75f) code = 2u;
    else if (a > 0.25f) code = 1u;
    else code = 0u;
    return code | (neg ? 8u : 0u);
}
// 16 values times inv into E2M1 codes in the sub-block layout (value j in byte j's low nibble,
// value j + 8 in its high nibble) - the software form of the cvt.e2m1x2 the sm_120 kernel uses.
__device__ __forceinline__ void e2m1_block(const float* x, float inv, uint32_t* w) {
    w[0] = w[1] = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t byte = (uint8_t)((e2m1_round_code(x[j + 8] * inv) << 4) | e2m1_round_code(x[j] * inv));
        w[j >> 2] |= (uint32_t) byte << (8 * (j & 3));
    }
}
// A sub-block's 16 dequantized values (codes w, scale sd_g) subtracted from x: the residual the
// second term rounds (the second term's amax is returned).
__device__ __forceinline__ float e2m1_residual(float* x, const uint32_t* w, float sd_g) {
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned c = (w[(j & 7) >> 2] >> (8 * (j & 3) + (j >= 8 ? 4 : 0))) & 15u;
        const float d = e2m1_value(c) * sd_g;
        x[j] -= d;
        m = fmaxf(m, fabsf(x[j]));
    }
    return m;
}
__device__ __forceinline__ void ld16(const float* p, float (&v)[16]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 t = reinterpret_cast<const float4*>(p)[q];
        v[4 * q] = t.x; v[4 * q + 1] = t.y; v[4 * q + 2] = t.z; v[4 * q + 3] = t.w;
    }
}
__device__ __forceinline__ void ld16(const uint16_t* p, float (&v)[16]) {
    const uint4 u0 = reinterpret_cast<const uint4*>(p)[0], u1 = reinterpret_cast<const uint4*>(p)[1];
    const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&words[q]));
        v[2 * q] = f.x; v[2 * q + 1] = f.y;
    }
}
// One UE4M3 scale byte for a 16-value block, exactly as the sm_120 quantizer rounds it.
__device__ __forceinline__ uint8_t e4m3_scale_byte(float bm, float inv_g) {
    return (uint8_t) __nv_cvt_float_to_fp8(bm * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float e4m3_scale_value(uint8_t sb, float g) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3))) * g;
}

// ---------------------------------------------------------------------------------------- quantizers

// One warp per row. TOKENS: row r goes to the token planes (codes [rows][cols/2], then scales
// [rows][cols/16], gs[r]); else to its expert's tile (bounds/tile_off). TWO: each row as two
// FP4 terms under one token scale, the k-tiles alternating first / second term of the same
// 128 columns. Same arithmetic as moe_fp4_quant.cuh's quantize_kernel.
template <int NBL, bool TOKENS, bool TWO = false, class XT = float>
__global__ void quantize_kernel(const XT* __restrict__ x, const int32_t* __restrict__ ids,
                                const int32_t* __restrict__ bounds, const int32_t* __restrict__ tile_off, int n,
                                uint8_t* __restrict__ a4, float* __restrict__ gs, int cols, int64_t ld, int64_t rows) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    int64_t pos = r, tile = 0;
    int rr = 0;
    if (!TOKENS) {
        int lo = 0, hi = n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bounds[mid] <= r) lo = mid; else hi = mid;
        }
        pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
        tile = pos / kTileTokens;
        rr = (int)(pos % kTileTokens);
    }
    const int nkt = (cols + kKTile - 1) / kKTile * (TWO ? 2 : 1), nb = cols / 16;
    const XT* xr = x + (ids ? ids[r] : r) * ld;
    float bm[NBL];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        float m = 0.0f;
        if (b < nb) {
            float v[16];
            ld16(xr + 16 * b, v);
#pragma unroll
            for (int j = 0; j < 16; ++j) m = fmaxf(m, fabsf(v[j]));
        }
        bm[i] = m;
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[pos] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    uint8_t* tbase = a4 + tile * ((int64_t) nkt * kAStage);
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        if (b >= nb) continue;
        const uint8_t sb = e4m3_scale_byte(bm[i], inv_g);
        const float sd_g = e4m3_scale_value(sb, g);
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
        if constexpr (TWO) {
            float xv[16];
            ld16(xr + 16 * b, xv);
            e2m1_block(xv, inv, w);
            const float m2 = e2m1_residual(xv, w, sd_g);
            const uint8_t sb2 = e4m3_scale_byte(m2, inv_g);
            const float sd2_g = e4m3_scale_value(sb2, g);
            const float raw_inv2 = sd2_g > 0.0f ? 1.0f / sd2_g : 0.0f;
            const float inv2 = isfinite(raw_inv2) ? raw_inv2 : 0.0f;
            uint32_t w2[2];
            e2m1_block(xv, inv2, w2);
            const int b1 = (b / 8) * 16 + (b % 8), b2 = b1 + 8;
            if (TOKENS) {
                *(uint2*)(a4 + r * cols + 8 * b1) = make_uint2(w[0], w[1]);
                *(uint2*)(a4 + r * cols + 8 * b2) = make_uint2(w2[0], w2[1]);
                a4[rows * cols + r * 2 * nb + b1] = sb;
                a4[rows * cols + r * 2 * nb + b2] = sb2;
            } else {
                const int lb = (b % 8) * 8;
                uint8_t* k1 = tbase + (int64_t)(2 * (b / 8)) * kAStage;
                uint8_t* k2 = k1 + kAStage;
                *(uint2*)(k1 + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
                k1[kACodeBytes + rr * 8 + (b % 8)] = sb;
                *(uint2*)(k2 + rr * 64 + swz(rr, lb)) = make_uint2(w2[0], w2[1]);
                k2[kACodeBytes + rr * 8 + (b % 8)] = sb2;
            }
            continue;
        }
        float v[16];
        ld16(xr + 16 * b, v);
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] *= inv;
        e2m1_block(v, 1.0f, w);
        if (TOKENS) {
            *(uint2*)(a4 + r * (cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
            a4[rows * (cols / 2) + r * nb + b] = sb;
            continue;
        }
        const int kt = b / 8, lb = (b % 8) * 8;
        uint8_t* ktp = tbase + (int64_t) kt * kAStage;
        *(uint2*)(ktp + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
        ktp[kACodeBytes + rr * 8 + (b % 8)] = sb;
    }
}

// FP16 rows to two-term FP4 tiles (the H rounding between gate/up and down). Single pass:
// each 16-value sub-block is loaded once into registers.
template <int NBL>
__global__ void quantize_f16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ bounds,
                                    const int32_t* __restrict__ tile_off, int n, uint8_t* __restrict__ a4,
                                    float* __restrict__ gs, int cols, int64_t ld, int64_t rows) {
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows || r >= bounds[n]) return;
    int lo = 0, hi = n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (bounds[mid] <= r) lo = mid; else hi = mid;
    }
    const int64_t pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
    const int64_t tile = pos / kTileTokens;
    const int rr = (int)(pos % kTileTokens);
    const int nkt = (cols + kKTile - 1) / kKTile * 2, nb = cols / 16;
    const uint16_t* xr = x + r * ld;
    float xv[NBL][16];
    float bm[NBL];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        float m = 0.0f;
        if (b < nb) {
            const uint4* p = (const uint4*)(xr + 16 * b);
            const uint4 u0 = p[0], u1 = p[1];
            const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&words[q]));
                xv[i][2 * q] = fv.x; xv[i][2 * q + 1] = fv.y;
                m = fmaxf(m, fmaxf(fabsf(fv.x), fabsf(fv.y)));
            }
        }
        bm[i] = m;
        amax = fmaxf(amax, m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0) gs[pos] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    uint8_t* tbase = a4 + tile * ((int64_t) nkt * kAStage);
#pragma unroll
    for (int i = 0; i < NBL; ++i) {
        const int b = lane + 32 * i;
        if (b >= nb) continue;
        const uint8_t sb = e4m3_scale_byte(bm[i], inv_g);
        const float sd_g = e4m3_scale_value(sb, g);
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2];
        e2m1_block(xv[i], inv, w);
        const float m2 = e2m1_residual(xv[i], w, sd_g);
        const uint8_t sb2 = e4m3_scale_byte(m2, inv_g);
        const float sd2_g = e4m3_scale_value(sb2, g);
        const float raw_inv2 = sd2_g > 0.0f ? 1.0f / sd2_g : 0.0f;
        const float inv2 = isfinite(raw_inv2) ? raw_inv2 : 0.0f;
        uint32_t w2[2];
        e2m1_block(xv[i], inv2, w2);
        const int lb = (b % 8) * 8;
        uint8_t* k1 = tbase + (int64_t)(2 * (b / 8)) * kAStage;
        uint8_t* k2 = k1 + kAStage;
        *(uint2*)(k1 + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
        k1[kACodeBytes + rr * 8 + (b % 8)] = sb;
        *(uint2*)(k2 + rr * 64 + swz(rr, lb)) = make_uint2(w2[0], w2[1]);
        k2[kACodeBytes + rr * 8 + (b % 8)] = sb2;
    }
}

// BF16 rows to one-term FP4 tiles (run_batch's H rounding). amax_out: record each row's amax
// and stop (TP phase 1); amax_in: quantize with the full row's amax instead of the row's own.
template <int COLS>
__global__ void quantize_bf16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ bounds,
                                     const int32_t* __restrict__ tile_off, int n, uint8_t* __restrict__ a4,
                                     float* __restrict__ gs, float* __restrict__ amax_out = nullptr,
                                     const float* __restrict__ amax_in = nullptr) {
    constexpr int kNb = COLS / 16, kNkt = COLS / kKTile, kNbl = (kNb + 31) / 32;
    const int64_t r0 = bounds[0], r1 = bounds[n];
    const int lane = threadIdx.x & 31;
    const int64_t warp_id = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int64_t warp_stride = (int64_t) gridDim.x * (blockDim.x >> 5);
    for (int64_t r = r0 + warp_id; r < r1; r += warp_stride) {
        int lo = 0, hi = n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bounds[mid] <= r) lo = mid; else hi = mid;
        }
        const int64_t pos = (int64_t) tile_off[lo] * kTileTokens + (r - bounds[lo]);
        const int64_t tile = pos / kTileTokens;
        const int rr = (int)(pos % kTileTokens);
        const uint16_t* xr = x + r * COLS;
        float xv[kNbl][16];
        float bm[kNbl];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < kNbl; ++i) {
            const int b = lane + 32 * i;
            float m = 0.0f;
            if (b < kNb) {
                const uint4* p = reinterpret_cast<const uint4*>(xr + 16 * b);
                const uint4 u0 = p[0], u1 = p[1];
                const uint32_t words[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[q]));
                    xv[i][2 * q] = f2.x; xv[i][2 * q + 1] = f2.y;
                    m = fmaxf(m, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                }
            }
            bm[i] = m;
            amax = fmaxf(amax, m);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        if (amax_out != nullptr) {
            if (lane == 0) amax_out[r] = amax;
            continue;
        }
        if (amax_in != nullptr) amax = amax_in[r];
        const float g = amax * (1.0f / (6.0f * 448.0f));
        if (lane == 0) gs[pos] = g;
        const float inv_g = amax > 0.0f ? 1.0f / g : 0.0f;
        uint8_t* tbase = a4 + tile * ((int64_t) kNkt * kAStage);
#pragma unroll
        for (int i = 0; i < kNbl; ++i) {
            const int b = lane + 32 * i;
            if (b >= kNb) continue;
            const uint8_t sb = e4m3_scale_byte(bm[i], inv_g);
            const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
            const float inv = sd > 0.0f ? 1.0f / (sd * g) : 0.0f;
            uint32_t w[2];
            e2m1_block(xv[i], inv, w);
            const int kt = b / 8, lb = (b % 8) * 8;
            uint8_t* ktp = tbase + (int64_t) kt * kAStage;
            *(uint2*)(ktp + rr * 64 + swz(rr, lb)) = make_uint2(w[0], w[1]);
            ktp[kACodeBytes + rr * 8 + (b % 8)] = sb;
        }
    }
}


// ------------------------------------------------------------------------------------------- GEMM
//
// One block: 128 activation rows x 64 weight rows (branch 0; SWIGLU adds branch 1 = the up rows),
// K in 128-value weight k-tiles, 64 values at a time. Packed codes and scales are staged in
// shared memory and dequantized to BF16 fragments in registers; BF16 k16 MMAs accumulate, with
// each 16-value group's scale product folded in FP32 per chunk. A rows come from an expert's
// tiles (TILED), from the token planes through ids (GATHER), or the same two through blk_off
// (FLAT). SWIGLU combines the gate/up accumulators with the blob's 16-byte tail, as mmq::swiglu.

// MoE tiles pack values j and j + 8 in one byte (sub-blocks of 16), so a k16 fragment's two
// consecutive K values come from the low nibbles of two adjacent bytes, and the +8 pair from
// their high nibbles.
