// src/kernels/cuda/fitq_common.cuh - header-only device helpers for FITQ 2.0 CUDA kernels (no __global__ definitions).
#pragma once

#include "basalt/kernels/cpu/fitq_cpu.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels::fitq_dev {

constexpr int kHad = 128;

static __device__ __constant__ uint32_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
static __device__ __constant__ uint32_t kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

struct FitqDevDesc {
    int mode_id, V, L, kS_c, f_bits, sc, delta, W;
    float centre;
};

static __device__ __constant__ FitqDevDesc kDevCodes[15] = {
    {19, 16, 32,  8, 0, 1, 0,  4,   1.5f},
    {17, 16, 32, 12, 0, 1, 0,  6,   1.0f},
    {16,  8, 32,  8, 0, 1, 0,  8,   7.5f},
    { 1,  8, 32, 10, 0, 1, 0, 10,  15.0f},
    { 1,  8, 32, 12, 0, 1, 0, 12,  15.0f},
    { 1,  4, 32,  7, 0, 1, 0, 14,  15.0f},
    { 2,  4, 32,  8, 0, 1, 0, 16,  22.5f},
    { 2,  4, 32, 10, 0, 1, 0, 20,  22.5f},
    { 1,  4, 32,  8, 1, 1, 8, 24,  19.0f},
    { 1,  4, 24,  6, 2, 1, 4, 28,  21.0f},
    { 2,  4, 32,  8, 2, 1, 4, 32,  28.5f},
    { 2,  4, 32, 10, 2, 1, 4, 36,  28.5f},
    { 2,  4, 32,  8, 3, 4, 7, 40, 114.5f},
    { 2,  4, 24,  6, 4, 3, 4, 44,  97.5f},
    { 3,  4, 32,  8, 4, 3, 4, 48, 120.0f},
};

struct FitqExpertTailDev {
    const float* gu_s_row;
    const float* dn_s_row;
    const uint32_t* gu_sign_in;
    const uint32_t* gu_sign_out;
    const uint32_t* dn_sign_in;
    const uint32_t* dn_sign_out;
    float unit_gu;
    float unit_d;
};

__device__ __forceinline__ size_t align16_dev(size_t n) { return (n + 15u) & ~size_t(15u); }
__device__ __forceinline__ size_t sign_bytes_dev(int n) { return align16_dev((size_t) ((n + 31) / 32) * 4u); }

__device__ __forceinline__ FitqExpertTailDev fitq_expert_tail_dev(const uint8_t* tail, int n_embd, int n_ff) {
    FitqExpertTailDev t{};
    size_t off = 0;
    t.gu_s_row = reinterpret_cast<const float*>(tail + off);
    off += align16_dev((size_t) (2 * n_ff) * 4u);
    t.dn_s_row = reinterpret_cast<const float*>(tail + off);
    off += align16_dev((size_t) n_embd * 4u);
    t.gu_sign_in = reinterpret_cast<const uint32_t*>(tail + off);
    off += sign_bytes_dev(n_embd);
    t.gu_sign_out = reinterpret_cast<const uint32_t*>(tail + off);
    off += sign_bytes_dev(2 * n_ff);
    t.dn_sign_in = reinterpret_cast<const uint32_t*>(tail + off);
    off += sign_bytes_dev(n_ff);
    t.dn_sign_out = reinterpret_cast<const uint32_t*>(tail + off);
    off += sign_bytes_dev(n_embd);
    const float* units = reinterpret_cast<const float*>(tail + off);
    t.unit_gu = units[0];
    t.unit_d = units[1];
    return t;
}

template <int CodeIdx>
struct FitqTraits;

#define DEF_FQ_TRAITS(IDX, MODE, VV, LL, KSC, FB, SC, DD, WW, CEN, XOR8) \
    template <> struct FitqTraits<IDX> {                                 \
        static constexpr int mode = MODE;                                \
        static constexpr int V = VV;                                     \
        static constexpr int L = LL;                                     \
        static constexpr int kS_c = KSC;                                 \
        static constexpr int f_bits = FB;                                \
        static constexpr int sc = SC;                                    \
        static constexpr int delta = DD;                                 \
        static constexpr int W = WW;                                     \
        static constexpr int n_steps = 256 / VV;                         \
        static constexpr int wc = (n_steps * KSC + 31) / 32;             \
        static constexpr int B = n_steps * KSC;                          \
        static constexpr float centre = CEN;                             \
        static constexpr bool xor_s8 = XOR8;                             \
        static constexpr float c_eff = XOR8 ? (CEN - 128.0f) : CEN;      \
    };

DEF_FQ_TRAITS(0,  19, 16, 32,  8, 0, 1, 0,  4,   1.5f, false)
DEF_FQ_TRAITS(1,  17, 16, 32, 12, 0, 1, 0,  6,   1.0f, false)
DEF_FQ_TRAITS(2,  16,  8, 32,  8, 0, 1, 0,  8,   7.5f, false)
DEF_FQ_TRAITS(3,   1,  8, 32, 10, 0, 1, 0, 10,  15.0f, false)
DEF_FQ_TRAITS(4,   1,  8, 32, 12, 0, 1, 0, 12,  15.0f, false)
DEF_FQ_TRAITS(5,   1,  4, 32,  7, 0, 1, 0, 14,  15.0f, false)
DEF_FQ_TRAITS(6,   2,  4, 32,  8, 0, 1, 0, 16,  22.5f, false)
DEF_FQ_TRAITS(7,   2,  4, 32, 10, 0, 1, 0, 20,  22.5f, false)
DEF_FQ_TRAITS(8,   1,  4, 32,  8, 1, 1, 8, 24,  19.0f, false)
DEF_FQ_TRAITS(9,   1,  4, 24,  6, 2, 1, 4, 28,  21.0f, false)
DEF_FQ_TRAITS(10,  2,  4, 32,  8, 2, 1, 4, 32,  28.5f, false)
DEF_FQ_TRAITS(11,  2,  4, 32, 10, 2, 1, 4, 36,  28.5f, false)
DEF_FQ_TRAITS(12,  2,  4, 32,  8, 3, 4, 7, 40, 114.5f, true)
DEF_FQ_TRAITS(13,  2,  4, 24,  6, 4, 3, 4, 44,  97.5f, true)
DEF_FQ_TRAITS(14,  3,  4, 32,  8, 4, 3, 4, 48, 120.0f, true)
#undef DEF_FQ_TRAITS

__device__ __forceinline__ float sign_mul_dev(const uint32_t* bits, int i) {
    return ((bits[i >> 5] >> (i & 31)) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    return v;
}

__device__ __forceinline__ int32_t warp_sum_i(int32_t v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

// Normalized Sylvester Hadamard-128 split into warp-shuffle H_32 and cross-warp 4-way butterfly (1 barrier total).
__device__ __forceinline__ float hadamard128_h32(float v, int tx) {
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
        const float b = __shfl_xor_sync(0xFFFFFFFFu, v, len);
        v = (tx & len) ? (b - v) : (v + b);
    }
    return v;
}

__device__ __forceinline__ float hadamard128_h4_from_sm(const float* sm, int tx) {
    const int lane = tx & 31;
    const float a0 = sm[lane], a1 = sm[lane + 32], a2 = sm[lane + 64], a3 = sm[lane + 96];
    const float u0 = (tx & 32) ? (a0 - a1) : (a0 + a1);
    const float u1 = (tx & 32) ? (a2 - a3) : (a2 + a3);
    const float res = (tx & 64) ? (u0 - u1) : (u0 + u1);
    return res * 0.08838834764831844f;   // 1.0f / sqrtf(128.0f)
}

__device__ __forceinline__ float hadamard128_reg(float v, float* sm, int tx) {
    sm[tx] = hadamard128_h32(v, tx);
    __syncthreads();
    return hadamard128_h4_from_sm(sm, tx);
}

// In-place normalized Sylvester Hadamard-128 (preserves sm[] output semantics for callers reading sm afterwards).
__device__ __forceinline__ void hadamard128_smem(float* sm, int tx) {
    const float r = hadamard128_reg(sm[tx], sm, tx);
    __syncthreads();
    sm[tx] = r;
    __syncthreads();
}

__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t q2_dev(uint32_t x) {
    return (x & 0x0F0F0F0Fu) + ((x >> 4) & 0x0F0F0F0Fu);
}

template <bool Enable>
struct FitqFine3Lane {
    __device__ __forceinline__ explicit FitqFine3Lane(int) {}
};

template <>
struct FitqFine3Lane<true> {
    int fa_src0, fb_src0, fa_sh, fb_sh;
    uint32_t fa_mask, fb_mask;

    __device__ __forceinline__ explicit FitqFine3Lane(int lane) {
        const int g = lane >> 3, s = lane & 7;
        fa_src0 = 3 * g + ((s < 6) ? (s >> 1) : (s - 6));
        fb_src0 = 3 * g + ((s == 6) ? 1 : 2);
        fa_sh = (s < 6) ? ((s & 1) * 3) : (s == 6 ? 6 : 7);
        fb_sh = (s == 6) ? 4 : 5;
        fa_mask = (s < 6) ? 0x07070707u : (s == 6 ? 0x03030303u : 0x01010101u);
        fb_mask = (s < 6) ? 0u : (s == 6 ? 0x04040404u : 0x06060606u);
    }
};

template <bool Separate>
struct FitqStep1Lane {
    __device__ __forceinline__ explicit FitqStep1Lane(int, int, int) {}
    __device__ __forceinline__ int get_wi1(int wi0) const { return wi0 ^ 8; }
    __device__ __forceinline__ int get_lwi1(int lwi0) const { return lwi0 ^ 8; }
    __device__ __forceinline__ int get_off1(int off0) const { return off0; }
};

template <>
struct FitqStep1Lane<true> {
    int wi1, lwi1, off1;

    __device__ __forceinline__ FitqStep1Lane(int w, int lw, int o) : wi1(w), lwi1(lw), off1(o) {}
    __device__ __forceinline__ int get_wi1(int) const { return wi1; }
    __device__ __forceinline__ int get_lwi1(int) const { return lwi1; }
    __device__ __forceinline__ int get_off1(int) const { return off1; }
};

// Per-lane precomputed indices for register-only warp-shuffle V=4 decoding (steps lane and lane+32).
template <int CodeIdx>
struct FitqV4Lane : private FitqFine3Lane<FitqTraits<CodeIdx>::f_bits == 3>,
                    private FitqStep1Lane<!(FitqTraits<CodeIdx>::kS_c == 8 && FitqTraits<CodeIdx>::L == 32 &&
                                            FitqTraits<CodeIdx>::wc == 16)> {
    using T = FitqTraits<CodeIdx>;
    static constexpr bool kByteAlignedStep = (T::kS_c == 8 && T::L == 32 && T::wc == 16);
    using Fine3Base = FitqFine3Lane<T::f_bits == 3>;
    using Step1Base = FitqStep1Lane<!kByteAlignedStep>;

    int wi0, lwi0, off0;
    uint32_t k0, k1;

    __device__ __forceinline__ static int step_s(int step) {
        int s = (step + 1) * T::kS_c - T::L;
        if (s < 0) s += T::B;
        return s;
    }

    __device__ __forceinline__ explicit FitqV4Lane(int lane)
        : Fine3Base(lane),
          Step1Base(step_s(lane + 32) >> 5,
                    ((step_s(lane + 32) >> 5) + 1 < T::wc) ? ((step_s(lane + 32) >> 5) + 1) : 0,
                    step_s(lane + 32) & 31) {
        const int s0 = step_s(lane);
        wi0 = s0 >> 5;
        lwi0 = (wi0 + 1 < T::wc) ? (wi0 + 1) : 0;
        off0 = s0 & 31;
        const int ph = lane & 3;
        k0 = kK0[ph];
        k1 = kK1[ph];
    }

    // Direct index variant for W > 32 (separate wc/wf loads, wf_off == 0) to keep bcda09d36's CodeIdx 14 schedule.
    template <int Half>
    __device__ __forceinline__ uint32_t fine_step_direct(uint32_t wf_reg, int t) const {
        constexpr uint32_t M = 0xFFFFFFFFu;
        if constexpr (T::f_bits == 0) {
            return 0u;
        } else if constexpr (T::f_bits == 1) {
            return (__shfl_sync(M, wf_reg, t >> 3) >> (t & 7)) & 0x01010101u;
        } else if constexpr (T::f_bits == 2) {
            const uint32_t u = __shfl_sync(M, wf_reg, t >> 2);
            return __funnelshift_r(u, u, (uint32_t) ((2 * (t & 3) - 2) & 31)) & 0x0C0C0C0Cu;
        } else if constexpr (T::f_bits == 4) {
            return (__shfl_sync(M, wf_reg, t >> 1) >> (4 * (t & 1))) & 0x0F0F0F0Fu;
        } else {
            const uint32_t ua = __shfl_sync(M, wf_reg, this->fa_src0 + Half * 12);
            const uint32_t ub = __shfl_sync(M, wf_reg, this->fb_src0 + Half * 12);
            return ((ua >> this->fa_sh) & this->fa_mask) | ((ub >> this->fb_sh) & this->fb_mask);
        }
    }

    template <int Half>
    __device__ __forceinline__ uint32_t fine_step(uint32_t wf_reg, int lane, int wf_off = 0) const {
        constexpr uint32_t M = 0xFFFFFFFFu;
        const int t = lane + Half * 32;
        if constexpr (T::f_bits == 0) {
            return 0u;
        } else if constexpr (T::f_bits == 1) {
            return (__shfl_sync(M, wf_reg, wf_off + (t >> 3)) >> (lane & 7)) & 0x01010101u;
        } else if constexpr (T::f_bits == 2) {
            const uint32_t u = __shfl_sync(M, wf_reg, wf_off + (t >> 2));
            return __funnelshift_r(u, u, (uint32_t) ((2 * (lane & 3) - 2) & 31)) & 0x0C0C0C0Cu;
        } else if constexpr (T::f_bits == 4) {
            return (__shfl_sync(M, wf_reg, wf_off + (t >> 1)) >> (4 * (lane & 1))) & 0x0F0F0F0Fu;
        } else {
            const uint32_t ua = __shfl_sync(M, wf_reg, wf_off + this->fa_src0 + Half * 12);
            const uint32_t ub = __shfl_sync(M, wf_reg, wf_off + this->fb_src0 + Half * 12);
            return ((ua >> this->fa_sh) & this->fa_mask) | ((ub >> this->fb_sh) & this->fb_mask);
        }
    }

    __device__ __forceinline__ uint32_t pack_step(uint32_t st, uint32_t fw) const {
        using T = FitqTraits<CodeIdx>;
        const uint32_t A = st * k0;
        uint32_t cw;
        if constexpr (T::mode == 1) {
            cw = q2_dev(A);
        } else if constexpr (T::mode == 2) {
            const uint32_t Bw = st * k1;
            cw = q2_dev(A) + (Bw & 0x0F0F0F0Fu);
        } else {
            const uint32_t Bw = st * k1;
            cw = q2_dev(A) + q2_dev(Bw);
        }
        uint32_t p;
        if constexpr (T::f_bits == 0) {
            p = cw;
        } else if constexpr (T::f_bits == 2 && T::sc == 1) {
            // f_bits == 2 (delta=4): fw is already scaled by 4 in fine_step.
            p = cw + fw;
        } else {
            p = (uint32_t) T::sc * cw + (uint32_t) T::delta * fw;
        }
        if constexpr (T::xor_s8) p ^= 0x80808080u;
        return p;
    }

    __device__ __forceinline__ void decode_from_reg(uint32_t wc_reg, uint32_t wf_reg, int lane,
                                                    int base_off, int wf_off, uint32_t& out0, uint32_t& out1) const {
        using T = FitqTraits<CodeIdx>;
        constexpr uint32_t M = 0xFFFFFFFFu;
        // __funnelshift_l(lo, hi, shift) computes (hi << shift) | (lo >> (32 - shift)).
        uint32_t st0 = __funnelshift_l(__shfl_sync(M, wc_reg, base_off + lwi0),
                                       __shfl_sync(M, wc_reg, base_off + wi0), off0);
        uint32_t st1 = __funnelshift_l(__shfl_sync(M, wc_reg, base_off + this->get_lwi1(lwi0)),
                                       __shfl_sync(M, wc_reg, base_off + this->get_wi1(wi0)), this->get_off1(off0));
        if constexpr (T::L == 24) {
            st0 >>= 8;
            st1 >>= 8;
        }
        out0 = pack_step(st0, fine_step<0>(wf_reg, lane, wf_off));
        out1 = pack_step(st1, fine_step<1>(wf_reg, lane, wf_off));
    }

    __device__ __forceinline__ void decode_tile(const uint32_t* w, int lane, uint32_t& out0, uint32_t& out1) const {
        using T = FitqTraits<CodeIdx>;
        // Use streaming __ldcs on weights so single-pass tile reads do not evict reused activations.
        if constexpr (T::W <= 32) {
            const uint32_t w_reg = (T::W == 32 || lane < T::W) ? __ldcs(w + lane) : 0u;
            decode_from_reg(w_reg, w_reg, lane, 0, T::wc, out0, out1);
        } else {
            constexpr uint32_t M = 0xFFFFFFFFu;
            const uint32_t wc_reg = (lane < T::wc) ? __ldcs(w + lane) : 0u;
            uint32_t wf_reg = 0u;
            if constexpr (T::f_bits > 0) {
                wf_reg = (lane < (T::W - T::wc)) ? __ldcs(w + T::wc + lane) : 0u;
            }
            uint32_t st0 = __funnelshift_l(__shfl_sync(M, wc_reg, lwi0), __shfl_sync(M, wc_reg, wi0), off0);
            uint32_t st1 = __funnelshift_l(__shfl_sync(M, wc_reg, this->get_lwi1(lwi0)),
                                           __shfl_sync(M, wc_reg, this->get_wi1(wi0)), this->get_off1(off0));
            if constexpr (T::L == 24) {
                st0 >>= 8;
                st1 >>= 8;
            }
            out0 = pack_step(st0, fine_step_direct<0>(wf_reg, lane));
            out1 = pack_step(st1, fine_step_direct<1>(wf_reg, lane + 32));
        }
    }

    __device__ __forceinline__ void decode_pair(const uint32_t* w_kt0, int lane, uint32_t (&a)[4]) const {
        using T = FitqTraits<CodeIdx>;
        if constexpr (T::W <= 16) {
            const uint32_t w_both = (T::W == 16 || lane < 2 * T::W) ? __ldcs(w_kt0 + lane) : 0u;
            decode_from_reg(w_both, w_both, lane, 0, T::wc, a[0], a[1]);
            decode_from_reg(w_both, w_both, lane, T::W, T::W + T::wc, a[2], a[3]);
        } else if constexpr (T::W <= 32) {
            const uint32_t w0 = (T::W == 32 || lane < T::W) ? __ldcs(w_kt0 + lane) : 0u;
            const uint32_t w1 = (T::W == 32 || lane < T::W) ? __ldcs(w_kt0 + T::W + lane) : 0u;
            decode_from_reg(w0, w0, lane, 0, T::wc, a[0], a[1]);
            decode_from_reg(w1, w1, lane, 0, T::wc, a[2], a[3]);
        } else {
            decode_tile(w_kt0, lane, a[0], a[1]);
            decode_tile(w_kt0 + T::W, lane, a[2], a[3]);
        }
    }
};

template <int CodeIdx>
__device__ __forceinline__ void decode_step_to_s8(const uint32_t* w, int t, uint8_t* out256) {
    using T = FitqTraits<CodeIdx>;
    int s0 = (t + 1) * T::kS_c - T::L;
    if (s0 < 0) s0 += T::B;
    const int wi = s0 >> 5, off = s0 & 31;
    const uint32_t hi = w[wi];
    const uint32_t lo = w[(wi + 1 < T::wc) ? (wi + 1) : 0];
    uint32_t st = __funnelshift_l(lo, hi, off);
    if constexpr (T::L == 24) st >>= 8;
    const int ph = t & 3;
    const uint32_t A = st * kK0[ph];
    const uint32_t Bw = st * kK1[ph];
    constexpr int nq = T::V / 4;
#pragma unroll
    for (int qi = 0; qi < nq; ++qi) {
        uint32_t cw = 0u;
        if constexpr (T::mode == 1) {
            cw = q2_dev((qi == 0) ? A : Bw);
        } else if constexpr (T::mode == 2) {
            cw = q2_dev(A) + (Bw & 0x0F0F0F0Fu);
        } else if constexpr (T::mode == 3) {
            cw = q2_dev(A) + q2_dev(Bw);
        } else if constexpr (T::mode == 16) {
            cw = (qi == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
        } else if constexpr (T::mode == 17) {
            const uint32_t S = A - ((A >> 1) & 0x55555555u);
            cw = (S >> (2 * qi)) & 0x03030303u;
        } else {
            cw = (A >> (2 * qi)) & 0x03030303u;
        }
        if constexpr (T::xor_s8) cw ^= 0x80808080u;
        *reinterpret_cast<uint32_t*>(out256 + t * T::V + 4 * qi) = cw;
    }
}

template <int CodeIdx>
__device__ __forceinline__ void decode_tile_s8_warp(const uint32_t* w, uint32_t* s_words, uint8_t* sm256, int lane) {
    using T = FitqTraits<CodeIdx>;
    for (int i = lane; i < T::W; i += 32) s_words[i] = __ldcs(w + i);
    __syncwarp();
    for (int t = lane; t < T::n_steps; t += 32) decode_step_to_s8<CodeIdx>(s_words, t, sm256);
    __syncwarp();
}

// Runtime-code variant for dequant kernels (keeps code size small).
__device__ __forceinline__ void decode_ring_u8_rt(int type, const uint32_t* w, uint8_t out256[256]) {
    const FitqDevDesc& c = kDevCodes[type - cpu::kFitqTypeBase];
    const int n_steps = 256 / c.V;
    const int wc = (n_steps * c.kS_c + 31) / 32;
    const int B = n_steps * c.kS_c;
    const uint32_t l_mask = (c.L == 32) ? 0xFFFFFFFFu : ((1u << c.L) - 1u);
    const uint32_t* pw = w + wc;
    for (int t = 0; t < n_steps; ++t) {
        int s0 = (t + 1) * c.kS_c - c.L;
        if (s0 < 0) s0 += B;
        const int wi = s0 >> 5, off = s0 & 31;
        const uint32_t st = __funnelshift_l(w[(wi + 1 < wc) ? (wi + 1) : 0], w[wi], off) & l_mask;
        const int ph = t & 3;
        const uint32_t A = st * kK0[ph], Bw = st * kK1[ph];
        uint32_t fw = 0u;
        if (c.f_bits == 1) fw = (pw[t >> 3] >> (t & 7)) & 0x01010101u;
        else if (c.f_bits == 2) fw = (pw[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
        else if (c.f_bits == 4) fw = (pw[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
        else if (c.f_bits == 3) {
            const int g = t >> 3, s = t & 7;
            const uint32_t u0 = pw[3 * g + 0], u1 = pw[3 * g + 1], u2 = pw[3 * g + 2];
            if (s == 0) fw = u0 & 0x07070707u;
            else if (s == 1) fw = (u0 >> 3) & 0x07070707u;
            else if (s == 2) fw = u1 & 0x07070707u;
            else if (s == 3) fw = (u1 >> 3) & 0x07070707u;
            else if (s == 4) fw = u2 & 0x07070707u;
            else if (s == 5) fw = (u2 >> 3) & 0x07070707u;
            else if (s == 6) fw = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            else fw = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
        const int nq = c.V / 4;
        for (int qi = 0; qi < nq; ++qi) {
            uint32_t cw = 0u;
            if (c.mode_id == 1) cw = q2_dev((qi == 0) ? A : Bw);
            else if (c.mode_id == 2) cw = q2_dev(A) + (Bw & 0x0F0F0F0Fu);
            else if (c.mode_id == 3) cw = q2_dev(A) + q2_dev(Bw);
            else if (c.mode_id == 16) cw = (qi == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
            else if (c.mode_id == 17) cw = ((A - ((A >> 1) & 0x55555555u)) >> (2 * qi)) & 0x03030303u;
            else cw = (A >> (2 * qi)) & 0x03030303u;
            *reinterpret_cast<uint32_t*>(out256 + t * c.V + 4 * qi) =
                (c.f_bits > 0) ? ((uint32_t) c.sc * cw + (uint32_t) c.delta * fw) : cw;
        }
    }
}

__device__ __forceinline__ int group_of_entry(const int32_t* grp_start, int ng, int e) {
    int lo = 0, hi = ng;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (grp_start[mid + 1] <= e) lo = mid + 1;
        else if (grp_start[mid] > e) hi = mid;
        else return mid;
    }
    return -1;
}

}  // namespace basalt::kernels::fitq_dev
