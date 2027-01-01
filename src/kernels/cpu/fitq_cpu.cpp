// src/kernels/cpu/fitq_cpu.cpp - FITQ 2.0 scalar reference decoder, activation prep, Hadamard-128,
// double-precision reference, expert row dispatch, and Engram packedrow decoder.
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

inline int get_bit_msb(const uint32_t* w, int bit_pos) noexcept {
    return (int) ((w[bit_pos >> 5] >> (31 - (bit_pos & 31))) & 1u);
}

inline void ring_word_counts(const FitqCodeDesc& c, int n_steps, int& wc, int& wf) noexcept {
    wc = (n_steps * c.kS_c + 31) / 32;
    if (c.f_bits == 0) wf = 0;
    else if (c.f_bits == 1) wf = (n_steps + 7) / 8;
    else if (c.f_bits == 2) wf = n_steps / 4;
    else if (c.f_bits == 3) wf = (3 * n_steps + 7) / 8;
    else wf = n_steps / 2;
}

inline float sign_mul(const uint32_t* bits, int i) noexcept {
    return ((bits[i >> 5] >> (i & 31)) & 1u) ? -1.0f : 1.0f;
}

inline void hadamard128_f32(float* v) noexcept {
    for (int len = 1; len < kFitqHad; len <<= 1) {
        for (int i = 0; i < kFitqHad; i += len << 1) {
            for (int j = i; j < i + len; ++j) {
                const float a = v[j], c = v[j + len];
                v[j] = a + c;
                v[j + len] = a - c;
            }
        }
    }
    const float scale = 1.0f / std::sqrt((float) kFitqHad);
    for (int i = 0; i < kFitqHad; ++i) v[i] *= scale;
}

inline void hadamard_f64(double* x, int n, int b) noexcept {
    const double scale = 1.0 / std::sqrt((double) b);
    for (int b0 = 0; b0 < n; b0 += b) {
        double* v = x + b0;
        for (int len = 1; len < b; len <<= 1) {
            for (int i = 0; i < b; i += len << 1) {
                for (int j = i; j < i + len; ++j) {
                    const double a = v[j], c = v[j + len];
                    v[j] = a + c;
                    v[j + len] = a - c;
                }
            }
        }
        for (int i = 0; i < b; ++i) v[i] *= scale;
    }
}

void prep_blocks_scalar(const float* x, const uint32_t* sign_in, int b0, int b1, FitqAct& a) noexcept {
    float buf[kFitqHad];
    for (int b = b0; b < b1; ++b) {
        const int off = b * kFitqHad;
        if (sign_in) {
            for (int i = 0; i < kFitqHad; ++i) buf[i] = x[off + i] * sign_mul(sign_in, off + i);
            hadamard128_f32(buf);
        } else {
            std::memcpy(buf, x + off, sizeof(buf));
        }
        float amax = 0.0f;
        for (int i = 0; i < kFitqHad; ++i) {
            const float av = std::fabs(buf[i]);
            if (av > amax) amax = av;
        }
        if (amax < 1e-8f) amax = 1e-8f;
        const float s_inv = 127.0f / amax;
        const float sc = amax / 127.0f;
        int32_t sa = 0;
        for (int i = 0; i < kFitqHad; ++i) {
            float r = std::nearbyintf(buf[i] * s_inv);
            if (r < -127.0f) r = -127.0f;
            if (r > 127.0f) r = 127.0f;
            const int8_t qv = (int8_t) (int) r;
            a.a[off + i] = qv;
            sa += (int32_t) qv;
        }
        a.scale[b] = sc;
        a.sum_a[b] = sa;
    }
}

void rows_scalar(int type, const uint8_t* w, const float* s_row, float unit, int n_in, const FitqAct* const* a, int nt,
                 float* const* out, int r0, int r1) noexcept {
    const float c_eff = fitq_c_eff(type);
    const int n_blocks = n_in / kFitqHad;
    if (type == kFitqPlain8) {
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = w + (size_t) r * (size_t) n_in;
            float acc[kFitqMaxTokens] = {};
            for (int b = 0; b < n_blocks; ++b) {
                const int off = b * kFitqHad;
                int32_t sum[kFitqMaxTokens] = {};
                for (int k = 0; k < kFitqHad; ++k) {
                    const int32_t qv = (int32_t) (int8_t) (wr[off + k] ^ 0x80u);
                    for (int t = 0; t < nt; ++t) sum[t] += qv * (int32_t) a[t]->a[off + k];
                }
                for (int t = 0; t < nt; ++t) acc[t] = std::fmaf((float) sum[t], a[t]->scale[b], acc[t]);
            }
            const float sc = s_row[r] * unit;
            for (int t = 0; t < nt; ++t) out[t][r] = sc * std::fmaf(-c_eff, a[t]->bias_term, acc[t]);
        }
        return;
    }
    const FitqCodeDesc& c = fitq_code_desc(type);
    const int kt_n = n_in / 16;
    int8_t qs[256];
    for (int band = r0 / 16; band < r1 / 16; ++band) {
        const uint32_t* wb = reinterpret_cast<const uint32_t*>(w) + (size_t) band * (size_t) kt_n * (size_t) c.W;
        float acc[kFitqMaxTokens][16] = {};
        for (int b = 0; b < n_blocks; ++b) {
            int32_t sum[kFitqMaxTokens][16] = {};
            for (int tk = 0; tk < 8; ++tk) {
                const int kt = b * 8 + tk;
                fitq_decode_ring_s8_256(type, wb + (size_t) kt * (size_t) c.W, qs);
                const int k0 = kt * 16;
                for (int rr = 0; rr < 16; ++rr) {
                    for (int cc = 0; cc < 16; ++cc) {
                        const int32_t qv = (int32_t) qs[rr * 16 + cc];
                        for (int t = 0; t < nt; ++t) sum[t][rr] += qv * (int32_t) a[t]->a[k0 + cc];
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

void finish_scalar(float* v, const uint32_t* sign_out, int r0, int r1) noexcept {
    for (int off = r0; off < r1; off += kFitqHad) {
        hadamard128_f32(v + off);
        if (sign_out)
            for (int i = 0; i < kFitqHad; ++i) v[off + i] *= sign_mul(sign_out, off + i);
    }
}

}  // namespace

void fitq_decode_ring_256(int type, const uint32_t* w, uint8_t q[256]) noexcept {
    const FitqCodeDesc& c = fitq_code_desc(type);
    const int n_steps = 256 / c.V;
    int wc = 0, wf = 0;
    ring_word_counts(c, n_steps, wc, wf);
    const int B = n_steps * c.kS_c;
    uint32_t fw[64] = {};
    if (c.f_bits > 0) {
        const uint32_t* pw = w + wc;
        if (c.f_bits == 1) {
            for (int g = 0; g < n_steps / 8; ++g) {
                const uint32_t u = pw[g];
                for (int s = 0; s < 8; ++s) fw[8 * g + s] = (u >> s) & 0x01010101u;
            }
        } else if (c.f_bits == 2) {
            for (int g = 0; g < n_steps / 4; ++g) {
                const uint32_t u = pw[g];
                for (int s = 0; s < 4; ++s) fw[4 * g + s] = (u >> (2 * s)) & 0x03030303u;
            }
        } else if (c.f_bits == 3) {
            for (int g = 0; g < n_steps / 8; ++g) {
                const uint32_t u0 = pw[3 * g + 0], u1 = pw[3 * g + 1], u2 = pw[3 * g + 2];
                fw[8 * g + 0] = u0 & 0x07070707u;
                fw[8 * g + 1] = (u0 >> 3) & 0x07070707u;
                fw[8 * g + 2] = u1 & 0x07070707u;
                fw[8 * g + 3] = (u1 >> 3) & 0x07070707u;
                fw[8 * g + 4] = u2 & 0x07070707u;
                fw[8 * g + 5] = (u2 >> 3) & 0x07070707u;
                fw[8 * g + 6] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                fw[8 * g + 7] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
        } else if (c.f_bits == 4) {
            for (int g = 0; g < n_steps / 2; ++g) {
                const uint32_t u = pw[g];
                fw[2 * g + 0] = u & 0x0F0F0F0Fu;
                fw[2 * g + 1] = (u >> 4) & 0x0F0F0F0Fu;
            }
        }
    }
    const uint32_t l_mask = (c.L == 32) ? 0xFFFFFFFFu : ((1u << c.L) - 1u);
    const bool aligned_ring = (B == 32 * wc);
    for (int t = 0; t < n_steps; ++t) {
        uint32_t st = 0;
        if (aligned_ring) {
            int s0 = (t + 1) * c.kS_c - c.L;
            if (s0 < 0) s0 += B;
            const int wi = s0 >> 5, off = s0 & 31;
            const uint32_t hi = w[wi];
            const uint32_t lo = w[(wi + 1 < wc) ? (wi + 1) : 0];
            const uint64_t comb = ((uint64_t) hi << 32) | (uint64_t) lo;
            st = (uint32_t) ((comb >> (64 - off - c.L)) & l_mask);
        } else {
            const int end_bit = (t + 1) * c.kS_c;
            for (int i = 0; i < c.L; ++i) {
                int pos = (end_bit - c.L + i) % B;
                if (pos < 0) pos += B;
                st = (st << 1) | (uint32_t) get_bit_msb(w, pos);
            }
        }
        const int ph = t & 3;
        const uint32_t A = st * kFitqK0[ph];
        const uint32_t Bw = st * kFitqK1[ph];
        const int nq = c.V / 4;
        for (int qi = 0; qi < nq; ++qi) {
            uint32_t cw = 0;
            if (c.mode_id == kFitqModeQ2) {
                const uint32_t X = (qi == 0) ? A : Bw;
                cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
            } else if (c.mode_id == kFitqModeQ3) {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
            } else if (c.mode_id == kFitqModeQ4) {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
            } else if (c.mode_id == kFitqModeU4V8) {
                cw = (qi == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
            } else if (c.mode_id == kFitqModeV16Tern) {
                const uint32_t S = A - ((A >> 1) & 0x55555555u);
                cw = (S >> (2 * qi)) & 0x03030303u;
            } else {
                cw = (A >> (2 * qi)) & 0x03030303u;
            }
            for (int e = 0; e < 4; ++e) {
                const int v = 4 * qi + e;
                const uint32_t cv = (cw >> (8 * e)) & 0xFFu;
                const uint32_t fv = (c.f_bits > 0 && v < 4) ? ((fw[t] >> (8 * v)) & 0xFFu) : 0u;
                q[t * c.V + v] = (uint8_t) ((uint32_t) c.sc * cv + (uint32_t) c.delta * fv);
            }
        }
    }
}

void fitq_decode_ring_s8_256(int type, const uint32_t* w, int8_t qs[256]) noexcept {
    uint8_t q[256];
    fitq_decode_ring_256(type, w, q);
    if (fitq_code_desc(type).xor_s8) {
        for (int i = 0; i < 256; ++i) qs[i] = (int8_t) (q[i] ^ 0x80u);
    } else {
        std::memcpy(qs, q, 256);
    }
}

void fitq_engram_row_f32(int row_type, float unit, const uint8_t* row, float* out) noexcept {
    uint16_t hbits = 0;
    std::memcpy(&hbits, row, 2);
    const float sc = f32_from_f16(hbits);
    const float centre = fitq_code_desc(row_type).centre;
    uint32_t words[48];
    const size_t wbytes = (size_t) fitq_code_desc(row_type).W * 4u;
    std::memcpy(words, row + 2, wbytes);
    uint8_t q[256];
    fitq_decode_ring_256(row_type, words, q);
    for (int i = 0; i < 256; ++i) out[i] = (((float) q[i] - centre) * unit) * sc;
}

void fitq_dequant_tilde_f32(int type, const uint8_t* w, const float* s_row, float unit, int n_in, int n_out, float* out) {
    if (type == kFitqPlain8) {
        for (int r = 0; r < n_out; ++r) {
            const float sr = s_row[r];
            const uint8_t* wr = w + (size_t) r * (size_t) n_in;
            float* dst = out + (size_t) r * (size_t) n_in;
            for (int c = 0; c < n_in; ++c) dst[c] = sr * (float) ((int) wr[c] - 128);
        }
        return;
    }
    const FitqCodeDesc& cd = fitq_code_desc(type);
    const int kt_n = n_in / 16, nt_n = n_out / 16;
    const uint32_t* ws = reinterpret_cast<const uint32_t*>(w);
    uint8_t q[256];
    for (int nt = 0; nt < nt_n; ++nt) {
        for (int kt = 0; kt < kt_n; ++kt) {
            fitq_decode_ring_256(type, ws + ((size_t) nt * (size_t) kt_n + (size_t) kt) * (size_t) cd.W, q);
            for (int rr = 0; rr < 16; ++rr) {
                const int r = nt * 16 + rr;
                const float sr = s_row[r];
                float* dst = out + (size_t) r * (size_t) n_in + kt * 16;
                for (int cc = 0; cc < 16; ++cc) dst[cc] = (((float) q[rr * 16 + cc] - cd.centre) * unit) * sr;
            }
        }
    }
}

void fitq_dense_ref_f64(int type, const uint8_t* w, const float* s_row, float unit, const uint32_t* sign_in,
                        const uint32_t* sign_out, int rot_in, int rot_out, int n_in, int n_out, const float* x,
                        int ld_x, int nt, float* y, int ld_y) {
    const size_t n = (size_t) n_in, m = (size_t) n_out;
    // Transform inputs in FP64: x_r = H_{rot_in}(s_in * x).
    double* xr = static_cast<double*>(std::malloc((size_t) nt * n * sizeof(double)));
    double* yt = static_cast<double*>(std::malloc((size_t) nt * m * sizeof(double)));
    double* wrow = static_cast<double*>(std::malloc(n * sizeof(double)));
    if (!xr || !yt || !wrow) {
        std::free(xr);
        std::free(yt);
        std::free(wrow);
        basalt::log::error("basalt", "fitq_dense_ref_f64: out of memory");
        std::abort();
    }
    for (int t = 0; t < nt; ++t) {
        double* dst = xr + (size_t) t * n;
        for (int k = 0; k < n_in; ++k) {
            const double sv = (rot_in > 1 && sign_in) ? (double) sign_mul(sign_in, k) : 1.0;
            dst[k] = (double) x[(size_t) t * (size_t) ld_x + (size_t) k] * sv;
        }
        if (rot_in > 1) hadamard_f64(dst, n_in, rot_in);
    }
    const double centre = type == kFitqPlain8 ? 128.0 : (double) fitq_code_desc(type).centre;
    const double u_d = type == kFitqPlain8 ? 1.0 : (double) unit;
    if (type == kFitqPlain8) {
        for (int r = 0; r < n_out; ++r) {
            const double sr = (double) s_row[r];
            const uint8_t* wr = w + (size_t) r * n;
            for (int k = 0; k < n_in; ++k) wrow[k] = sr * (double) ((int) wr[k] - 128);
            for (int t = 0; t < nt; ++t) {
                double acc = 0.0;
                const double* xv = xr + (size_t) t * n;
                for (int k = 0; k < n_in; ++k) acc += wrow[k] * xv[k];
                yt[(size_t) t * m + (size_t) r] = acc;
            }
        }
    } else {
        const FitqCodeDesc& cd = fitq_code_desc(type);
        const int kt_n = n_in / 16, nt_n = n_out / 16;
        const uint32_t* ws = reinterpret_cast<const uint32_t*>(w);
        uint8_t q[256];
        double band_buf[16 * 16];
        for (int nb = 0; nb < nt_n; ++nb) {
            for (int t = 0; t < nt; ++t)
                for (int rr = 0; rr < 16; ++rr) yt[(size_t) t * m + (size_t) (nb * 16 + rr)] = 0.0;
            for (int kt = 0; kt < kt_n; ++kt) {
                fitq_decode_ring_256(type, ws + ((size_t) nb * (size_t) kt_n + (size_t) kt) * (size_t) cd.W, q);
                for (int rr = 0; rr < 16; ++rr) {
                    const double sr = (double) s_row[nb * 16 + rr];
                    for (int cc = 0; cc < 16; ++cc)
                        band_buf[rr * 16 + cc] = (((double) q[rr * 16 + cc] - centre) * u_d) * sr;
                }
                for (int t = 0; t < nt; ++t) {
                    const double* xv = xr + (size_t) t * n + (size_t) kt * 16;
                    for (int rr = 0; rr < 16; ++rr) {
                        double acc = 0.0;
                        for (int cc = 0; cc < 16; ++cc) acc += band_buf[rr * 16 + cc] * xv[cc];
                        yt[(size_t) t * m + (size_t) (nb * 16 + rr)] += acc;
                    }
                }
            }
        }
    }
    for (int t = 0; t < nt; ++t) {
        double* dst = yt + (size_t) t * m;
        if (rot_out > 1) hadamard_f64(dst, n_out, rot_out);
        for (int r = 0; r < n_out; ++r) {
            const double sv = (rot_out > 1 && sign_out) ? (double) sign_mul(sign_out, r) : 1.0;
            y[(size_t) t * (size_t) ld_y + (size_t) r] = (float) (dst[r] * sv);
        }
    }
    std::free(xr);
    std::free(yt);
    std::free(wrow);
}

void fitq_finalize_bias(FitqAct& a, int n) noexcept {
    const int nb = n / kFitqHad;
    float bias = 0.0f;
    for (int b = 0; b < nb; ++b) bias = std::fmaf(a.scale[b], (float) a.sum_a[b], bias);
    a.bias_term = bias;
}

void fitq_prep_blocks(Exl3Isa isa, const float* x, const uint32_t* sign_in, int b0, int b1, FitqAct& a) {
    if (b0 >= b1) return;
    if constexpr (platform::kArm64) {
        if (isa == Exl3Isa::neon) { fitq_detail::prep_blocks_neon(x, sign_in, b0, b1, a); return; }
    } else {
        if (isa == Exl3Isa::avx512) { fitq_detail::prep_blocks_avx512(x, sign_in, b0, b1, a); return; }
        if (isa == Exl3Isa::avx2) { fitq_detail::prep_blocks_avx2(x, sign_in, b0, b1, a); return; }
    }
    prep_blocks_scalar(x, sign_in, b0, b1, a);
}

void fitq_prep(Exl3Isa isa, const float* x, const uint32_t* sign_in, int n, FitqAct& a) {
    fitq_prep_blocks(isa, x, sign_in, 0, n / kFitqHad, a);
    fitq_finalize_bias(a, n);
    a.sign_ptr = sign_in;
}

void fitq_rows(Exl3Isa isa, int type, const uint8_t* w, const float* s_row, float unit, int n_in,
               const FitqAct* const* a, int nt, float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    if constexpr (platform::kArm64) {
        if (isa == Exl3Isa::neon) { fitq_detail::rows_neon(type, w, s_row, unit, n_in, a, nt, out, r0, r1); return; }
    } else {
        if (isa == Exl3Isa::avx512) { fitq_detail::rows_avx512(type, w, s_row, unit, n_in, a, nt, out, r0, r1); return; }
        if (isa == Exl3Isa::avx2) { fitq_detail::rows_avx2(type, w, s_row, unit, n_in, a, nt, out, r0, r1); return; }
    }
    rows_scalar(type, w, s_row, unit, n_in, a, nt, out, r0, r1);
}

void fitq_finish(Exl3Isa isa, float* v, const uint32_t* sign_out, int r0, int r1) {
    if (r0 >= r1) return;
    if constexpr (platform::kArm64) {
        if (isa == Exl3Isa::neon) { fitq_detail::finish_neon(v, sign_out, r0, r1); return; }
    } else {
        if (isa == Exl3Isa::avx512) { fitq_detail::finish_avx512(v, sign_out, r0, r1); return; }
        if (isa == Exl3Isa::avx2) { fitq_detail::finish_avx2(v, sign_out, r0, r1); return; }
    }
    finish_scalar(v, sign_out, r0, r1);
}

void fitq_gu_rows_prepped_one(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const FitqAct* const* act, int nt,
                              float* const* out, int r0, int r1, bool up) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const FitqExpertTail tl = fitq_expert_tail(blob + f.bytes - f.tail, ne, nf);
    const size_t mat_off = up ? f.up_off : 0u;
    const float* sr = up ? (tl.gu_s_row + nf) : tl.gu_s_row;
    fitq_rows(isa, f.gu_type, blob + mat_off, sr, tl.unit_gu, ne, act, nt, out, r0, r1);
}

void fitq_gu_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const FitqAct* const* act, int nt,
                          float* const* g_out, float* const* u_out, int r0, int r1) {
    fitq_gu_rows_prepped_one(isa, f, blob, act, nt, g_out, r0, r1, false);
    fitq_gu_rows_prepped_one(isa, f, blob, act, nt, u_out, r0, r1, true);
}

void fitq_gu_rows_raw(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                      float* const* g_out, float* const* u_out, int r0, int r1) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const FitqExpertTail tl = fitq_expert_tail(blob + f.bytes - f.tail, ne, nf);
    FitqAct acts[kFitqMaxTokens];
    const FitqAct* ptrs[kFitqMaxTokens] = {};
    for (int t = 0; t < nt; ++t) {
        fitq_prep(isa, x[t], tl.gu_sign_in, ne, acts[t]);
        ptrs[t] = &acts[t];
    }
    fitq_gu_rows_prepped(isa, f, blob, ptrs, nt, g_out, u_out, r0, r1);
}

void fitq_gu_finish_swiglu(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt, float* const* g_buf,
                           float* const* u_buf, float* const* ff) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const FitqExpertTail tl = fitq_expert_tail(blob + f.bytes - f.tail, ne, nf);
    const SwiGlu sw{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    const uint32_t* u_sign = tl.gu_sign_out + (nf / 32);
    for (int t = 0; t < nt; ++t) {
        fitq_finish(isa, g_buf[t], tl.gu_sign_out, 0, nf);
        fitq_finish(isa, u_buf[t], u_sign, 0, nf);
        for (int r = 0; r < nf; ++r) ff[t][r] = swiglu(sw, g_buf[t][r], u_buf[t][r]);
    }
}

void fitq_gu_finish_prep_blocks(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt, float* const* g_buf,
                                float* const* u_buf, FitqAct* const* d_act, int b0, int b1) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const FitqExpertTail tl = fitq_expert_tail(blob + f.bytes - f.tail, ne, nf);
    const SwiGlu sw{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    const uint32_t* u_sign = tl.gu_sign_out + (nf / 32);
    const int r0 = b0 * kFitqHad, r1 = b1 * kFitqHad;
    for (int t = 0; t < nt; ++t) {
        fitq_finish(isa, g_buf[t], tl.gu_sign_out, r0, r1);
        fitq_finish(isa, u_buf[t], u_sign, r0, r1);
        for (int r = r0; r < r1; ++r) g_buf[t][r] = swiglu(sw, g_buf[t][r], u_buf[t][r]);
        fitq_prep_blocks(isa, g_buf[t], tl.dn_sign_in, b0, b1, *d_act[t]);
    }
}

void fitq_gu_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* x, int nt,
                  float* const* ff, int r0, int r1) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const int b0 = (r0 + kFitqHad - 1) & ~(kFitqHad - 1);
    const int b1 = (r1 + kFitqHad - 1) & ~(kFitqHad - 1);
    if (b0 >= b1) return;
    const FitqExpertTail tl = fitq_expert_tail(blob + f.bytes - f.tail, ne, nf);
    const SwiGlu sw{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    const uint32_t* u_sign = tl.gu_sign_out + (nf / 32);
    FitqAct acts[kFitqMaxTokens];
    const FitqAct* ptrs[kFitqMaxTokens] = {};
    float u_tmp[kFitqMaxTokens][kNativeMaxFF];
    float* u_ptrs[kFitqMaxTokens];
    for (int t = 0; t < nt; ++t) {
        fitq_prep(isa, x[t], tl.gu_sign_in, ne, acts[t]);
        ptrs[t] = &acts[t];
        u_ptrs[t] = u_tmp[t];
    }
    fitq_gu_rows_prepped(isa, f, blob, ptrs, nt, ff, u_ptrs, b0, b1);
    for (int t = 0; t < nt; ++t) {
        fitq_finish(isa, ff[t], tl.gu_sign_out, b0, b1);
        fitq_finish(isa, u_ptrs[t], u_sign, b0, b1);
        for (int r = b0; r < b1; ++r) ff[t][r] = swiglu(sw, ff[t][r], u_ptrs[t][r]);
    }
}

void fitq_down_rows_prepped_raw(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const FitqAct* const* d_act,
                                int nt, float* const* out, int r0, int r1) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const FitqExpertTail tl = fitq_expert_tail(blob + f.bytes - f.tail, ne, nf);
    fitq_rows(isa, f.d_type, blob + f.down_off, tl.dn_s_row, tl.unit_d, nf, d_act, nt, out, r0, r1);
}

void fitq_down_finish_blocks(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, int nt, float* const* out, int b0,
                             int b1) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const FitqExpertTail tl = fitq_expert_tail(blob + f.bytes - f.tail, ne, nf);
    for (int t = 0; t < nt; ++t) fitq_finish(isa, out[t], tl.dn_sign_out, b0 * kFitqHad, b1 * kFitqHad);
}

void fitq_down_rows_prepped(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const FitqAct* const* d_act, int nt,
                            float* const* out, int r0, int r1) {
    const int b0 = (r0 + kFitqHad - 1) & ~(kFitqHad - 1);
    const int b1 = (r1 + kFitqHad - 1) & ~(kFitqHad - 1);
    if (b0 >= b1) return;
    fitq_down_rows_prepped_raw(isa, f, blob, d_act, nt, out, b0, b1);
    fitq_down_finish_blocks(isa, f, blob, nt, out, b0 / kFitqHad, b1 / kFitqHad);
}

void fitq_down_rows(Exl3Isa isa, const NativeFmt& f, const uint8_t* blob, const float* const* h, int nt,
                    float* const* out, int r0, int r1) {
    const int ne = (int) f.n_embd, nf = (int) f.n_ff;
    const FitqExpertTail tl = fitq_expert_tail(blob + f.bytes - f.tail, ne, nf);
    FitqAct acts[kFitqMaxTokens];
    const FitqAct* ptrs[kFitqMaxTokens] = {};
    for (int t = 0; t < nt; ++t) {
        fitq_prep(isa, h[t], tl.dn_sign_in, nf, acts[t]);
        ptrs[t] = &acts[t];
    }
    fitq_down_rows_prepped(isa, f, blob, ptrs, nt, out, r0, r1);
}

void fitq_dense_rows_cpu(Exl3Isa isa, const FitqMatHeader& hdr, int type, const uint8_t* blob, const float* x,
                         int ld_x, int nt, float* y, int ld_y) {
    const int n_in = (int) hdr.n_in, n_out = (int) hdr.n_out;
    float unit = 1.0f;
    std::memcpy(&unit, &hdr.unit_bits, 4);
    const float* s_row = reinterpret_cast<const float*>(blob + fitq_dense_srow_off(type, n_in, n_out));
    const uint32_t* sign_in =
        hdr.rot_in > 1 ? reinterpret_cast<const uint32_t*>(blob + fitq_dense_sign_in_off(type, n_in, n_out)) : nullptr;
    const uint32_t* sign_out =
        hdr.rot_out > 1
            ? reinterpret_cast<const uint32_t*>(blob + fitq_dense_sign_out_off(type, n_in, n_out, hdr.rot_in))
            : nullptr;
    const uint8_t* w = blob + sizeof(FitqMatHeader);
    for (int t0 = 0; t0 < nt; t0 += kFitqMaxTokens) {
        const int cur = nt - t0 < kFitqMaxTokens ? nt - t0 : kFitqMaxTokens;
        FitqAct acts[kFitqMaxTokens];
        const FitqAct* aptrs[kFitqMaxTokens];
        float* yptrs[kFitqMaxTokens];
        for (int t = 0; t < cur; ++t) {
            fitq_prep(isa, x + (size_t) (t0 + t) * (size_t) ld_x, sign_in, n_in, acts[t]);
            aptrs[t] = &acts[t];
            yptrs[t] = y + (size_t) (t0 + t) * (size_t) ld_y;
        }
        fitq_rows(isa, type, w, s_row, unit, n_in, aptrs, cur, yptrs, 0, n_out);
        if (hdr.rot_out > 1)
            for (int t = 0; t < cur; ++t) fitq_finish(isa, yptrs[t], sign_out, 0, n_out);
    }
}

}  // namespace basalt::kernels::cpu
