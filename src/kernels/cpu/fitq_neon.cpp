// src/kernels/cpu/fitq_neon.cpp - FITQ 2.0 Arm64 NEON kernels (Armv8.2-a+dotprod).
// Bit-identical to fitq_cpu.cpp scalar reference on every code (fq0p5..fq6 and plain8).
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/platform/compiler.hpp"

#include <arm_neon.h>
#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu::fitq_detail {
namespace {

BASALT_FORCEINLINE void fwht128_neon(float32x4_t r[32]) noexcept {
    static constexpr uint32_t kEvenMaskData[4] = {0xFFFFFFFFu, 0u, 0xFFFFFFFFu, 0u};
    const uint32x4_t kEvenMask = vld1q_u32(kEvenMaskData);
    for (int i = 0; i < 32; ++i) {
        float32x4_t v = r[i];
        const float32x4_t rev = vrev64q_f32(v);
        v = vbslq_f32(kEvenMask, vaddq_f32(v, rev), vsubq_f32(rev, v));
        const float32x2_t lo = vget_low_f32(v);
        const float32x2_t hi = vget_high_f32(v);
        r[i] = vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi));
    }
    for (int len = 1; len < 32; len <<= 1) {
        for (int i = 0; i < 32; i += len << 1) {
            for (int j = i; j < i + len; ++j) {
                const float32x4_t a = r[j], c = r[j + len];
                r[j] = vaddq_f32(a, c);
                r[j + len] = vsubq_f32(a, c);
            }
        }
    }
    const float32x4_t scale = vdupq_n_f32(1.0f / std::sqrt((float) kFitqHad));
    for (int i = 0; i < 32; ++i) r[i] = vmulq_f32(r[i], scale);
}

}  // namespace

void prep_blocks_neon(const float* x, const uint32_t* sign_in, int b0, int b1, FitqAct& a) {
    float32x4_t r[32];
    const float32x4_t vmin = vdupq_n_f32(-127.0f);
    const float32x4_t vmax = vdupq_n_f32(127.0f);
    for (int b = b0; b < b1; ++b) {
        const int off = b * kFitqHad;
        if (sign_in) {
            const uint32_t* sp = sign_in + (off >> 5);
            for (int w = 0; w < 4; ++w) {
                const uint32_t bits = sp[w];
                for (int j = 0; j < 8; ++j) {
                    const int i = w * 8 + j;
                    float32x4_t v = vld1q_f32(x + off + i * 4);
                    const uint32_t m0 = ((bits >> (j * 4 + 0)) & 1u) ? 0x80000000u : 0u;
                    const uint32_t m1 = ((bits >> (j * 4 + 1)) & 1u) ? 0x80000000u : 0u;
                    const uint32_t m2 = ((bits >> (j * 4 + 2)) & 1u) ? 0x80000000u : 0u;
                    const uint32_t m3 = ((bits >> (j * 4 + 3)) & 1u) ? 0x80000000u : 0u;
                    const uint32_t sm[4] = {m0, m1, m2, m3};
                    v = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v), vld1q_u32(sm)));
                    r[i] = v;
                }
            }
            fwht128_neon(r);
        } else {
            for (int i = 0; i < 32; ++i) r[i] = vld1q_f32(x + off + i * 4);
        }
        float32x4_t mx = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; ++i) mx = vmaxq_f32(mx, vabsq_f32(r[i]));
        float amax = vmaxvq_f32(mx);
        if (amax < 1e-8f) amax = 1e-8f;
        const float32x4_t s_inv = vdupq_n_f32(127.0f / amax);
        const float sc = amax / 127.0f;
        int32x4_t sa_v = vdupq_n_s32(0);
        for (int i = 0; i < 8; ++i) {
            int32_t qbuf[16];
            for (int k = 0; k < 4; ++k) {
                float32x4_t qf = vrndnq_f32(vmulq_f32(r[i * 4 + k], s_inv));
                qf = vmaxq_f32(vmin, vminq_f32(vmax, qf));
                const int32x4_t qi = vcvtq_s32_f32(qf);
                sa_v = vaddq_s32(sa_v, qi);
                vst1q_s32(qbuf + k * 4, qi);
            }
            const int16x8_t lo = vcombine_s16(vqmovn_s32(vld1q_s32(qbuf)), vqmovn_s32(vld1q_s32(qbuf + 4)));
            const int16x8_t hi = vcombine_s16(vqmovn_s32(vld1q_s32(qbuf + 8)), vqmovn_s32(vld1q_s32(qbuf + 12)));
            vst1q_s8(a.a + off + i * 16, vcombine_s8(vqmovn_s16(lo), vqmovn_s16(hi)));
        }
        a.scale[b] = sc;
        a.sum_a[b] = vaddvq_s32(sa_v);
    }
}

void rows_neon(int type, const uint8_t* w, const float* s_row, float unit, int n_in, const FitqAct* const* a, int nt,
               float* const* out, int r0, int r1) {
    const float c_eff = fitq_c_eff(type);
    const int n_blocks = n_in / kFitqHad;
    if (type == kFitqPlain8) {
        const uint8x16_t kXor = vdupq_n_u8(0x80u);
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = w + (size_t) r * (size_t) n_in;
            float acc[kFitqMaxTokens] = {};
            for (int b = 0; b < n_blocks; ++b) {
                const int off = b * kFitqHad;
                int32x4_t sum[kFitqMaxTokens];
                for (int t = 0; t < nt; ++t) sum[t] = vdupq_n_s32(0);
                for (int k = 0; k < kFitqHad; k += 16) {
                    const int8x16_t qv = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(wr + off + k), kXor));
                    for (int t = 0; t < nt; ++t) sum[t] = vdotq_s32(sum[t], qv, vld1q_s8(a[t]->a + off + k));
                }
                for (int t = 0; t < nt; ++t)
                    acc[t] = std::fmaf((float) vaddvq_s32(sum[t]), a[t]->scale[b], acc[t]);
            }
            const float sc = s_row[r] * unit;
            for (int t = 0; t < nt; ++t) out[t][r] = sc * std::fmaf(-c_eff, a[t]->bias_term, acc[t]);
        }
        return;
    }
    const FitqCodeDesc& c = fitq_code_desc(type);
    const int kt_n = n_in / 16;
    alignas(16) int8_t qs[256];
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint32_t* wb = reinterpret_cast<const uint32_t*>(w) + (size_t) band * (size_t) kt_n * (size_t) c.W;
        float acc[kFitqMaxTokens][16] = {};
        for (int b = 0; b < n_blocks; ++b) {
            int32_t sum[kFitqMaxTokens][16] = {};
            for (int tk = 0; tk < 8; ++tk) {
                const int kt = b * 8 + tk;
                fitq_decode_ring_s8_256(type, wb + (size_t) kt * (size_t) c.W, qs);
                const int k0 = kt * 16;
                int8x16_t av[kFitqMaxTokens];
                for (int t = 0; t < nt; ++t) av[t] = vld1q_s8(a[t]->a + k0);
                for (int rr = 0; rr < 16; ++rr) {
                    const int8x16_t qv = vld1q_s8(qs + rr * 16);
                    for (int t = 0; t < nt; ++t) {
                        const int32x4_t dv = vdotq_s32(vdupq_n_s32(0), qv, av[t]);
                        sum[t][rr] += vaddvq_s32(dv);
                    }
                }
            }
            for (int rr = 0; rr < 16; ++rr)
                for (int t = 0; t < nt; ++t) acc[t][rr] = std::fmaf((float) sum[t][rr], a[t]->scale[b], acc[t][rr]);
        }
        for (int rr = 0; rr < 16; ++rr) {
            const int r = band * 16 + rr;
            const float sc = s_row[r] * unit;
            for (int t = 0; t < nt; ++t) out[t][r] = sc * std::fmaf(-c_eff, a[t]->bias_term, acc[t][rr]);
        }
    }
}

void finish_neon(float* v, const uint32_t* sign_out, int r0, int r1) {
    float32x4_t r[32];
    for (int off = r0; off < r1; off += kFitqHad) {
        for (int i = 0; i < 32; ++i) r[i] = vld1q_f32(v + off + i * 4);
        fwht128_neon(r);
        if (sign_out) {
            const uint32_t* sp = sign_out + (off >> 5);
            for (int w = 0; w < 4; ++w) {
                const uint32_t bits = sp[w];
                for (int j = 0; j < 8; ++j) {
                    const int i = w * 8 + j;
                    const uint32_t m0 = ((bits >> (j * 4 + 0)) & 1u) ? 0x80000000u : 0u;
                    const uint32_t m1 = ((bits >> (j * 4 + 1)) & 1u) ? 0x80000000u : 0u;
                    const uint32_t m2 = ((bits >> (j * 4 + 2)) & 1u) ? 0x80000000u : 0u;
                    const uint32_t m3 = ((bits >> (j * 4 + 3)) & 1u) ? 0x80000000u : 0u;
                    const uint32_t sm[4] = {m0, m1, m2, m3};
                    r[i] = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(r[i]), vld1q_u32(sm)));
                    vst1q_f32(v + off + i * 4, r[i]);
                }
            }
        } else {
            for (int i = 0; i < 32; ++i) vst1q_f32(v + off + i * 4, r[i]);
        }
    }
}

}  // namespace basalt::kernels::cpu::fitq_detail
