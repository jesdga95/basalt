// tests/kernels/moe_iq_test.cpp - Unit tests and microbenchmark for prefill::iq.
//
//     build/moe_iq_test            correctness suite (CTest; exits 77 without sm_80+ GPU)
//     build/moe_iq_test --bench    correctness suite + ABBA shape timing vs moe_mmq
//
// Checks:
//   (1) All 7 uniform formats (Q2_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) and 4 mixed
//       (gu_type, d_type) pairs through iq::group() (including null blob skip and non-zero base_off),
//       with both unclamped (limit == 0) and clamped (limit == 7) SwiGLU:
//         - exact group_total_ptr / slot / src invariants
//         - ha-anchored CPU FP64 down reference (rms_rel < 5e-4, max_rel < 5e-3)
//         - full end-to-end CPU FP64 reference via ggml to_float (cos_sim > 0.9999, rms_rel < 5e-3)
//         - moe_mmq cross-check (cos_sim > 0.999, rms_rel < 2.5e-2)
//   (2) iq::group_from_bounds() with empty experts (bounds[e] == bounds[e+1] and blobs[e] == nullptr),
//       straddling kTileRows = 128 boundaries (0, 1, 127, 128, 129, 260), plus an all-empty call.
//   (3) Batch-width invariance (T = 1, 37, 129, 257) and row-position invariance (rows 0, 127, 128, 255):
//       bitwise identical output bits.
//   (4) Edge cases: zero/subnormal activations (no NaN/Inf) and +2-byte misaligned blobs in padded buffers.
#include "basalt/ggml/ggml.h"
#include "basalt/prefill/moe_iq.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace iq = basalt::prefill::iq;
namespace mmq = basalt::prefill::mmq;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "moe_iq_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;
    explicit DevBuf(size_t n = 0) { alloc(n); }
    ~DevBuf() {
        if (p) cudaFree(p);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void alloc(size_t n) {
        if (p) cudaFree(p);
        p = nullptr;
        bytes = n;
        if (n > 0) ck(cudaMalloc(&p, n), "cudaMalloc");
    }
    template <typename T> T* as() const { return static_cast<T*>(p); }
    void up(const void* src, const char* tag) { ck(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice), tag); }
    void down(void* dst, const char* tag) const { ck(cudaMemcpy(dst, p, bytes, cudaMemcpyDeviceToHost), tag); }
};

const char* type_name(int t) {
    switch (t) {
        case GGML_TYPE_Q2_K: return "Q2_K";
        case GGML_TYPE_IQ1_S: return "IQ1_S";
        case GGML_TYPE_IQ2_XXS: return "IQ2_XXS";
        case GGML_TYPE_IQ2_XS: return "IQ2_XS";
        case GGML_TYPE_IQ2_S: return "IQ2_S";
        case GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
        case GGML_TYPE_IQ3_S: return "IQ3_S";
        default: return "?";
    }
}

size_t row_bytes(int t, int cols) {
    const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) t);
    return (size_t) (cols / tr->blck_size) * tr->type_size;
}

iq::Geom make_geom(int gu_type, int d_type, int n_embd, int n_ff, float clamp) {
    iq::Geom g;
    g.gu_type = gu_type;
    g.d_type = d_type;
    g.n_embd = n_embd;
    g.n_ff = n_ff;
    g.gu_row = row_bytes(gu_type, n_embd);
    g.d_row = row_bytes(d_type, n_ff);
    g.up_off = (size_t) n_ff * g.gu_row;
    g.down_off = 2 * g.up_off;
    g.clamp = clamp;
    return g;
}

size_t blob_bytes(const iq::Geom& g) { return g.down_off + (size_t) g.n_embd * g.d_row; }

// Fill quantized rows with valid random code bytes and small finite FP16 super-block scales so SwiGLU
// stays finite and exercises both normal and clamped regimes cleanly.
void fill_quant_matrix(int t, int rows, int cols, uint8_t* dst, std::mt19937& rng) {
    const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) t);
    const size_t bs = tr->type_size;
    const size_t nblk = (size_t) rows * (size_t) (cols / tr->blck_size);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> man_dist(0, 1023);
    std::uniform_int_distribution<int> sgn_dist(0, 1);
    int exp_lo = 8, exp_hi = 10;
    if (t == GGML_TYPE_IQ1_S) {
        exp_lo = 9;
        exp_hi = 12;
    } else if (t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_Q2_K) {
        exp_lo = 6;
        exp_hi = 8;
    } else if (t == GGML_TYPE_IQ3_S) {
        exp_lo = 4;
        exp_hi = 6;
    }
    std::uniform_int_distribution<int> exp_dist(exp_lo, exp_hi);
    for (size_t i = 0; i < nblk * bs; ++i) dst[i] = (uint8_t) byte_dist(rng);
    for (size_t b = 0; b < nblk; ++b) {
        uint8_t* blk = dst + b * bs;
        auto rand_fp16 = [&]() -> uint16_t {
            const uint16_t s = (uint16_t) (sgn_dist(rng) ? 0x8000u : 0u);
            return (uint16_t) (s | ((uint16_t) exp_dist(rng) << 10) | (uint16_t) man_dist(rng));
        };
        if (t == GGML_TYPE_Q2_K) {
            // block_q2_K stores {d, dmin} as two fp16 values at bytes 80..83.
            const uint16_t d = rand_fp16();
            const uint16_t dmin = rand_fp16();
            std::memcpy(blk + 80, &d, 2);
            std::memcpy(blk + 82, &dmin, 2);
        } else {
            // IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S store fp16 d at bytes 0..1.
            const uint16_t d = rand_fp16();
            std::memcpy(blk, &d, 2);
        }
    }
}

void fill_blob(const iq::Geom& g, uint8_t* dst, std::mt19937& rng) {
    fill_quant_matrix(g.gu_type, g.n_ff, g.n_embd, dst, rng);
    fill_quant_matrix(g.gu_type, g.n_ff, g.n_embd, dst + g.up_off, rng);
    fill_quant_matrix(g.d_type, g.n_embd, g.n_ff, dst + g.down_off, rng);
}

std::vector<float> dequant_matrix(int t, const uint8_t* src, int rows, int cols) {
    const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) t);
    const size_t rb = row_bytes(t, cols);
    std::vector<float> out((size_t) rows * (size_t) cols);
    for (int r = 0; r < rows; ++r) tr->to_float(src + (size_t) r * rb, out.data() + (size_t) r * cols, cols);
    return out;
}

void dequant_iq_act_row(const uint8_t* row, int cols, std::vector<double>& out) {
    out.resize((size_t) cols);
    for (int b = 0; b < cols / 64; ++b) {
        const uint8_t* p = row + (size_t) b * 80;
        float d0 = 0.0f, d1 = 0.0f;
        std::memcpy(&d0, p + 64, 4);
        std::memcpy(&d1, p + 68, 4);
        for (int k = 0; k < 32; ++k) {
            out[(size_t) b * 64 + k] = (double) (int8_t) p[k] * (double) d0;
            out[(size_t) b * 64 + 32 + k] = (double) (int8_t) p[32 + k] * (double) d1;
        }
    }
}

void quant_dequant_act_row_ref(const double* in, int cols, std::vector<double>& out) {
    out.resize((size_t) cols);
    for (int b = 0; b < cols / 32; ++b) {
        double am = 0.0;
        for (int k = 0; k < 32; ++k) am = std::max(am, std::abs(in[(size_t) b * 32 + k]));
        const float d = (float) am / 127.0f;
        const float inv = am > 0.0 ? 127.0f / (float) am : 0.0f;
        for (int k = 0; k < 32; ++k) {
            const int q = (int) std::nearbyint((float) in[(size_t) b * 32 + k] * inv);
            out[(size_t) b * 32 + k] = (double) q * (double) d;
        }
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double rms_rel = 0.0;
    double cos_sim = 1.0;
    bool finite = true;
};

ErrStats compare_vecs(const float* got, const double* ref, size_t n) {
    ErrStats s;
    double num = 0.0, den = 0.0, dot = 0.0, g2 = 0.0, r2 = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = got[i], r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            s.finite = false;
            return s;
        }
        const double diff = std::abs(g - r);
        max_abs = std::max(max_abs, diff);
        num += diff * diff;
        den += r * r;
        dot += g * r;
        g2 += g * g;
        r2 += r * r;
    }
    const double ref_rms = n > 0 ? std::sqrt(den / (double) n) : 0.0;
    s.max_abs = max_abs;
    s.max_rel = max_abs / std::max(1.0, ref_rms);
    s.rms_rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    s.cos_sim = (g2 > 0.0 && r2 > 0.0) ? dot / (std::sqrt(g2) * std::sqrt(r2)) : 1.0;
    return s;
}

ErrStats compare_f32(const float* got, const float* ref, size_t n) {
    std::vector<double> rd(n);
    for (size_t i = 0; i < n; ++i) rd[i] = ref[i];
    return compare_vecs(got, rd.data(), n);
}

// Run one (gu_type, d_type, clamp) pair through iq::group() + iq::run(), verify against:
//   (a) ha-anchored CPU FP64 down reference (exact arithmetic check),
//   (b) full end-to-end CPU FP64 reference,
//   (c) moe_mmq end-to-end output.
bool check_format_pair(int gu_type, int d_type, float clamp, uint32_t seed,
                       int n_embd = 512, int n_ff = 256, int E = 6, int T = 140) {
    const int k = 2;
    const int64_t n_pairs = (int64_t) T * k;
    const int skip_e = 2;
    const int32_t base_off_val = 17;
    const iq::Geom g = make_geom(gu_type, d_type, n_embd, n_ff, clamp);
    const size_t bb = blob_bytes(g);
    const size_t stride = (bb + 255) & ~size_t(255);

    std::mt19937 rng(seed);
    std::vector<uint8_t> h_blobs((size_t) E * stride, 0);
    for (int e = 0; e < E; ++e) fill_blob(g, h_blobs.data() + (size_t) e * stride, rng);

    const float x_std = (clamp > 0.0f) ? 5.0f : 0.8f;
    std::normal_distribution<float> nd(0.0f, x_std);
    std::vector<float> hx((size_t) T * n_embd);
    for (float& v : hx) v = nd(rng);

    std::vector<int32_t> h_ids((size_t) n_pairs);
    for (int t = 0; t < T; ++t) {
        const int e0 = (t * 5 + 1) % E;
        const int e1 = (e0 + 1 + (t % (E - 1))) % E;
        h_ids[(size_t) t * k + 0] = e0;
        h_ids[(size_t) t * k + 1] = e1;
    }

    DevBuf d_blobs(h_blobs.size());
    ck(cudaMemcpy(d_blobs.p, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice), "blobs H2D");
    std::vector<const void*> h_ptrs((size_t) E, nullptr);
    for (int e = 0; e < E; ++e)
        h_ptrs[(size_t) e] = (e == skip_e) ? nullptr : (const void*) ((const uint8_t*) d_blobs.p + (size_t) e * stride);
    DevBuf d_ptrs((size_t) E * sizeof(const void*));
    ck(cudaMemcpy(d_ptrs.p, h_ptrs.data(), d_ptrs.bytes, cudaMemcpyHostToDevice), "ptrs H2D");

    DevBuf d_x(hx.size() * 4);
    ck(cudaMemcpy(d_x.p, hx.data(), d_x.bytes, cudaMemcpyHostToDevice), "x H2D");
    DevBuf d_ids((size_t) n_pairs * 4);
    ck(cudaMemcpy(d_ids.p, h_ids.data(), d_ids.bytes, cudaMemcpyHostToDevice), "ids H2D");
    DevBuf d_base(4);
    ck(cudaMemcpy(d_base.p, &base_off_val, 4, cudaMemcpyHostToDevice), "base H2D");

    DevBuf d_xa(iq::act_bytes(T, n_embd));
    DevBuf d_scr(iq::group_bytes(n_pairs, E));
    DevBuf d_slot((size_t) n_pairs * 4);
    DevBuf d_src((size_t) n_pairs * 4);
    DevBuf d_ha(iq::act_bytes(n_pairs, n_ff));
    const int64_t dm_rows = n_pairs + base_off_val + 8;
    DevBuf d_dm((size_t) dm_rows * n_embd * 4);

    std::vector<int32_t> init_slot((size_t) n_pairs, -1);
    ck(cudaMemcpy(d_slot.p, init_slot.data(), d_slot.bytes, cudaMemcpyHostToDevice), "slot init");
    ck(cudaMemset(d_dm.p, 0, d_dm.bytes), "dm zero");

    iq::quantize_act(d_x.as<float>(), T, n_embd, d_xa.p, nullptr);
    iq::group(d_ids.as<int32_t>(), n_pairs, k, E, d_ptrs.as<const void*>(), d_scr.p, d_slot.as<int32_t>(),
              d_src.as<int32_t>(), d_base.as<int32_t>(), nullptr);
    iq::run(g, E, n_pairs, d_ptrs.as<const void*>(), d_scr.p, d_xa.p, d_src.as<int32_t>(), d_ha.p,
                   d_dm.as<float>(), d_base.as<int32_t>(), nullptr);
    ck(cudaDeviceSynchronize(), "iq::run");

    int32_t total = -1;
    ck(cudaMemcpy(&total, iq::group_total_ptr(d_scr.p, E), 4, cudaMemcpyDeviceToHost), "total D2H");
    std::vector<int32_t> h_slot((size_t) n_pairs), h_src((size_t) n_pairs);
    ck(cudaMemcpy(h_slot.data(), d_slot.p, d_slot.bytes, cudaMemcpyDeviceToHost), "slot D2H");
    ck(cudaMemcpy(h_src.data(), d_src.p, d_src.bytes, cudaMemcpyDeviceToHost), "src D2H");

    int32_t expect_total = 0;
    for (int64_t i = 0; i < n_pairs; ++i)
        if (h_ids[(size_t) i] != skip_e) ++expect_total;
    if (total != expect_total) {
        std::fprintf(stderr, "FAIL %s/%s group total=%d want=%d\n", type_name(gu_type), type_name(d_type), total,
                     expect_total);
        return false;
    }

    std::vector<int> seen((size_t) total, 0);
    std::vector<int> pair_of_pos((size_t) total, -1);
    for (int64_t i = 0; i < n_pairs; ++i) {
        if (h_ids[(size_t) i] == skip_e) {
            if (h_slot[(size_t) i] != -1) {
                std::fprintf(stderr, "FAIL %s/%s skipped expert wrote slot[%lld]=%d\n", type_name(gu_type),
                             type_name(d_type), (long long) i, h_slot[(size_t) i]);
                return false;
            }
            continue;
        }
        const int p = h_slot[(size_t) i] - base_off_val;
        if (p < 0 || p >= total || seen[(size_t) p] || h_src[(size_t) p] != (int32_t) (i / k)) {
            std::fprintf(stderr, "FAIL %s/%s bad slot/src at pair %lld (p=%d src=%d want_tok=%lld)\n",
                         type_name(gu_type), type_name(d_type), (long long) i, p,
                         (p >= 0 && p < total) ? h_src[(size_t) p] : -1, (long long) (i / k));
            return false;
        }
        seen[(size_t) p] = 1;
        pair_of_pos[(size_t) p] = (int) i;
    }

    std::vector<uint8_t> h_xa(d_xa.bytes), h_ha(d_ha.bytes);
    std::vector<float> h_dm((size_t) dm_rows * n_embd);
    ck(cudaMemcpy(h_xa.data(), d_xa.p, d_xa.bytes, cudaMemcpyDeviceToHost), "xa D2H");
    ck(cudaMemcpy(h_ha.data(), d_ha.p, d_ha.bytes, cudaMemcpyDeviceToHost), "ha D2H");
    ck(cudaMemcpy(h_dm.data(), d_dm.p, d_dm.bytes, cudaMemcpyDeviceToHost), "dm D2H");

    // Verify prefix/suffix rows outside [base_off, base_off + total) were not touched.
    for (int r = 0; r < base_off_val; ++r)
        for (int c = 0; c < n_embd; ++c)
            if (h_dm[(size_t) r * n_embd + c] != 0.0f) {
                std::fprintf(stderr, "FAIL %s/%s clobbered dm prefix row %d\n", type_name(gu_type), type_name(d_type),
                             r);
                return false;
            }
    for (int64_t r = base_off_val + total; r < dm_rows; ++r)
        for (int c = 0; c < n_embd; ++c)
            if (h_dm[(size_t) r * n_embd + c] != 0.0f) {
                std::fprintf(stderr, "FAIL %s/%s clobbered dm suffix row %lld\n", type_name(gu_type),
                             type_name(d_type), (long long) r);
                return false;
            }

    // Dequantize expert matrices and compute both ha-anchored FP64 down reference and full end-to-end FP64 reference.
    std::vector<std::vector<float>> wg((size_t) E), wu((size_t) E), wd((size_t) E);
    for (int e = 0; e < E; ++e) {
        if (e == skip_e) continue;
        const uint8_t* bl = h_blobs.data() + (size_t) e * stride;
        wg[(size_t) e] = dequant_matrix(gu_type, bl, n_ff, n_embd);
        wu[(size_t) e] = dequant_matrix(gu_type, bl + g.up_off, n_ff, n_embd);
        wd[(size_t) e] = dequant_matrix(d_type, bl + g.down_off, n_embd, n_ff);
    }

    std::vector<double> ref_dn_ha((size_t) total * n_embd, 0.0);
    std::vector<double> ref_e2e((size_t) total * n_embd, 0.0);
    std::vector<double> xq_row, ha_row, h_ref((size_t) n_ff), h_qref;
    const size_t xa_ld = iq::act_bytes(1, n_embd);
    const size_t ha_ld = iq::act_bytes(1, n_ff);
    int64_t clamp_hits = 0;
    for (int p = 0; p < total; ++p) {
        const int pair = pair_of_pos[(size_t) p];
        const int tok = pair / k;
        const int e = h_ids[(size_t) pair];
        dequant_iq_act_row(h_xa.data() + (size_t) tok * xa_ld, n_embd, xq_row);
        dequant_iq_act_row(h_ha.data() + (size_t) p * ha_ld, n_ff, ha_row);
        for (int f = 0; f < n_ff; ++f) {
            double gt = 0.0, up = 0.0;
            const float* gr = wg[(size_t) e].data() + (size_t) f * n_embd;
            const float* ur = wu[(size_t) e].data() + (size_t) f * n_embd;
            for (int c = 0; c < n_embd; ++c) {
                gt += (double) gr[c] * xq_row[(size_t) c];
                up += (double) ur[c] * xq_row[(size_t) c];
            }
            if (clamp > 0.0f) {
                if (gt > (double) clamp || std::abs(up) > (double) clamp) ++clamp_hits;
                gt = std::min(gt, (double) clamp);
                up = std::max(std::min(up, (double) clamp), -(double) clamp);
            }
            h_ref[(size_t) f] = (gt / (1.0 + std::exp(-gt))) * up;
        }
        quant_dequant_act_row_ref(h_ref.data(), n_ff, h_qref);
        for (int r = 0; r < n_embd; ++r) {
            const float* dr = wd[(size_t) e].data() + (size_t) r * n_ff;
            double s_ha = 0.0, s_e2e = 0.0;
            for (int f = 0; f < n_ff; ++f) {
                s_ha += (double) dr[f] * ha_row[(size_t) f];
                s_e2e += (double) dr[f] * h_qref[(size_t) f];
            }
            ref_dn_ha[(size_t) p * n_embd + r] = s_ha;
            ref_e2e[(size_t) p * n_embd + r] = s_e2e;
        }
    }

    const float* got_dm = h_dm.data() + (size_t) base_off_val * n_embd;
    const ErrStats e_ha = compare_vecs(got_dm, ref_dn_ha.data(), (size_t) total * n_embd);
    const ErrStats e_full = compare_vecs(got_dm, ref_e2e.data(), (size_t) total * n_embd);

    // Cross-check against moe_mmq using the exact same blobs, grouped order, and clamp.
    std::vector<std::vector<int>> by_e((size_t) E);
    for (int p = 0; p < total; ++p) by_e[(size_t) h_ids[(size_t) pair_of_pos[(size_t) p]]].push_back(p);
    std::vector<int32_t> m_bnd((size_t) E + 1, 0), m_tok((size_t) total), m_pos((size_t) total);
    std::vector<const void*> h_wgu((size_t) E, nullptr), h_wdn((size_t) E, nullptr);
    int32_t m_cur = 0;
    int64_t m_max_rows = 0;
    for (int e = 0; e < E; ++e) {
        m_bnd[(size_t) e] = m_cur;
        const uint8_t* ptr = (e == skip_e) ? nullptr : (d_blobs.as<uint8_t>() + (size_t) e * stride);
        h_wgu[(size_t) e] = ptr;
        h_wdn[(size_t) e] = ptr ? ptr + g.down_off : nullptr;
        m_max_rows = std::max<int64_t>(m_max_rows, (int64_t) by_e[(size_t) e].size());
        for (int p : by_e[(size_t) e]) {
            m_tok[(size_t) m_cur] = h_src[(size_t) p];
            m_pos[(size_t) m_cur] = p;
            ++m_cur;
        }
    }
    m_bnd[(size_t) E] = m_cur;

    DevBuf dm_bnd(m_bnd.size() * 4), dm_tok(m_tok.size() * 4), dm_pos(m_pos.size() * 4), dm_id((size_t) total * 4);
    DevBuf dm_wgu((size_t) E * sizeof(void*)), dm_wdn((size_t) E * sizeof(void*));
    DevBuf dm_xq1(mmq::q8_bytes(total, n_embd)), dm_xq2(mmq::q8_bytes(total, n_ff));
    DevBuf dm_gu((size_t) total * 2 * n_ff * 4), dm_out((size_t) total * n_embd * 4);
    ck(cudaMemcpy(dm_bnd.p, m_bnd.data(), dm_bnd.bytes, cudaMemcpyHostToDevice), "mmq bnd");
    ck(cudaMemcpy(dm_tok.p, m_tok.data(), dm_tok.bytes, cudaMemcpyHostToDevice), "mmq tok");
    ck(cudaMemcpy(dm_pos.p, m_pos.data(), dm_pos.bytes, cudaMemcpyHostToDevice), "mmq pos");
    ck(cudaMemcpy(dm_wgu.p, h_wgu.data(), dm_wgu.bytes, cudaMemcpyHostToDevice), "mmq wgu");
    ck(cudaMemcpy(dm_wdn.p, h_wdn.data(), dm_wdn.bytes, cudaMemcpyHostToDevice), "mmq wdn");
    mmq::iota(dm_id.as<int32_t>(), total, nullptr);

    mmq::Context ctx;
    mmq::quantize(d_x.as<float>(), dm_tok.as<int32_t>(), dm_xq1.p, gu_type, n_embd, n_embd, total, nullptr);
    mmq::Product pgu;
    pgu.w_ptrs = dm_wgu.as<const void*>();
    pgu.type = gu_type;
    pgu.w_rows = 2 * n_ff;
    pgu.w_cols = n_embd;
    pgu.n = E;
    pgu.xq = dm_xq1.p;
    pgu.bounds = dm_bnd.as<int32_t>();
    pgu.ids = dm_id.as<int32_t>();
    pgu.total_rows = total;
    pgu.max_rows = m_max_rows;
    pgu.dst = dm_gu.as<float>();
    pgu.ld_dst = 2 * n_ff;
    ctx.run(pgu, nullptr);
    mmq::swiglu_clamped_quantize(dm_gu.as<float>(), nullptr, dm_xq2.p, d_type, total, n_ff, clamp, nullptr, nullptr,
                                 clamp <= 0.0f);
    mmq::Product pdn;
    pdn.w_ptrs = dm_wdn.as<const void*>();
    pdn.type = d_type;
    pdn.w_rows = n_embd;
    pdn.w_cols = n_ff;
    pdn.n = E;
    pdn.xq = dm_xq2.p;
    pdn.bounds = dm_bnd.as<int32_t>();
    pdn.ids = dm_pos.as<int32_t>();
    pdn.total_rows = total;
    pdn.max_rows = m_max_rows;
    pdn.dst = dm_out.as<float>();
    pdn.ld_dst = n_embd;
    ctx.run(pdn, nullptr);
    ck(cudaDeviceSynchronize(), "mmq ref");

    std::vector<float> h_mmq((size_t) total * n_embd);
    ck(cudaMemcpy(h_mmq.data(), dm_out.p, dm_out.bytes, cudaMemcpyDeviceToHost), "mmq D2H");
    const ErrStats e_mmq = compare_f32(got_dm, h_mmq.data(), (size_t) total * n_embd);

    const bool clamp_ok = (clamp <= 0.0f) || (clamp_hits > 0);
    const bool ok = e_ha.finite && e_full.finite && e_mmq.finite && clamp_ok && e_ha.rms_rel < 5e-4 &&
                    e_ha.max_rel < 5e-3 && e_full.cos_sim > 0.9999 && e_full.rms_rel < 5e-3 &&
                    e_mmq.cos_sim > 0.999 && e_mmq.rms_rel < 2.5e-2;
    std::printf(
        "  %-7s/%-7s clamp=%3.1f: ha_fp64 abs=%.2e rel=%.2e | e2e_fp64 abs=%.2e rms=%.2e cos=%.6f | "
        "mmq abs=%.2e rms=%.2e cos=%.6f%s\n",
        type_name(gu_type), type_name(d_type), clamp, e_ha.max_abs, e_ha.max_rel, e_full.max_abs, e_full.rms_rel,
        e_full.cos_sim, e_mmq.max_abs, e_mmq.rms_rel, e_mmq.cos_sim, ok ? "" : " [FAIL]");
    if (!clamp_ok) std::fprintf(stderr, "FAIL %s/%s clamp=%.1f never triggered\n", type_name(gu_type), type_name(d_type), clamp);
    return ok;
}

// Check iq::group_from_bounds() with empty experts (blobs[e] == nullptr), boundary row counts, and all-empty call.
bool check_group_from_bounds() {
    const int n_embd = 512, n_ff = 256;
    const int counts[] = {0, 1, 0, 127, 128, 129, 0, 260, 0};
    const int E = (int) (sizeof(counts) / sizeof(counts[0]));
    const int T = 97;
    const iq::Geom g = make_geom(GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S, n_embd, n_ff, 7.0f);
    const size_t stride = (blob_bytes(g) + 255) & ~size_t(255);

    std::vector<int32_t> h_bnd((size_t) E + 1, 0);
    for (int e = 0; e < E; ++e) h_bnd[(size_t) e + 1] = h_bnd[(size_t) e] + counts[e];
    const int total = h_bnd[(size_t) E];

    std::mt19937 rng(777);
    std::vector<uint8_t> h_blobs((size_t) E * stride, 0);
    for (int e = 0; e < E; ++e)
        if (counts[e] > 0) fill_blob(g, h_blobs.data() + (size_t) e * stride, rng);

    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> hx((size_t) T * n_embd);
    for (float& v : hx) v = nd(rng);
    std::vector<int32_t> h_src((size_t) total);
    for (int i = 0; i < total; ++i) h_src[(size_t) i] = (i * 13 + 5) % T;

    DevBuf d_blobs(h_blobs.size());
    ck(cudaMemcpy(d_blobs.p, h_blobs.data(), d_blobs.bytes, cudaMemcpyHostToDevice), "bnd blobs");
    std::vector<const void*> h_ptrs((size_t) E, nullptr);
    for (int e = 0; e < E; ++e)
        h_ptrs[(size_t) e] =
            counts[e] > 0 ? (const void*) ((const uint8_t*) d_blobs.p + (size_t) e * stride) : nullptr;
    DevBuf d_ptrs((size_t) E * sizeof(const void*));
    ck(cudaMemcpy(d_ptrs.p, h_ptrs.data(), d_ptrs.bytes, cudaMemcpyHostToDevice), "bnd ptrs");

    DevBuf d_x(hx.size() * 4), d_bnd(h_bnd.size() * 4), d_src(h_src.size() * 4);
    ck(cudaMemcpy(d_x.p, hx.data(), d_x.bytes, cudaMemcpyHostToDevice), "bnd x");
    ck(cudaMemcpy(d_bnd.p, h_bnd.data(), d_bnd.bytes, cudaMemcpyHostToDevice), "bnd bnd");
    ck(cudaMemcpy(d_src.p, h_src.data(), d_src.bytes, cudaMemcpyHostToDevice), "bnd src");

    DevBuf d_xa(iq::act_bytes(T, n_embd)), d_scr(iq::group_bytes(total, E)), d_ha(iq::act_bytes(total, n_ff));
    DevBuf d_dm((size_t) total * n_embd * 4);
    iq::quantize_act(d_x.as<float>(), T, n_embd, d_xa.p, nullptr);
    iq::group_from_bounds(d_bnd.as<int32_t>(), E, d_scr.p, nullptr);
    iq::gate_up(g, E, total, d_ptrs.as<const void*>(), d_scr.p, d_xa.p, d_src.as<int32_t>(), d_ha.p, nullptr);
    iq::down(g, E, total, d_ptrs.as<const void*>(), d_scr.p, d_ha.p, d_dm.as<float>(), nullptr, nullptr);
    ck(cudaDeviceSynchronize(), "group_from_bounds split gate_up/down");

    std::vector<uint8_t> h_ha(d_ha.bytes);
    std::vector<float> h_dm((size_t) total * n_embd);
    ck(cudaMemcpy(h_ha.data(), d_ha.p, d_ha.bytes, cudaMemcpyDeviceToHost), "bnd ha");
    ck(cudaMemcpy(h_dm.data(), d_dm.p, d_dm.bytes, cudaMemcpyDeviceToHost), "bnd dm");

    std::vector<double> ref((size_t) total * n_embd, 0.0), ha_row;
    const size_t ha_ld = iq::act_bytes(1, n_ff);
    for (int e = 0; e < E; ++e) {
        if (counts[e] == 0) continue;
        const std::vector<float> wd = dequant_matrix(g.d_type, h_blobs.data() + (size_t) e * stride + g.down_off, n_embd, n_ff);
        for (int p = h_bnd[(size_t) e]; p < h_bnd[(size_t) e + 1]; ++p) {
            dequant_iq_act_row(h_ha.data() + (size_t) p * ha_ld, n_ff, ha_row);
            for (int r = 0; r < n_embd; ++r) {
                double s = 0.0;
                const float* dr = wd.data() + (size_t) r * n_ff;
                for (int f = 0; f < n_ff; ++f) s += (double) dr[f] * ha_row[(size_t) f];
                ref[(size_t) p * n_embd + r] = s;
            }
        }
    }
    const ErrStats err = compare_vecs(h_dm.data(), ref.data(), (size_t) total * n_embd);

    // Also test all-empty bounds with all-null blob pointers (zero tiles, zero faults).
    std::vector<int32_t> z_bnd((size_t) E + 1, 0);
    std::vector<const void*> z_ptrs((size_t) E, nullptr);
    ck(cudaMemcpy(d_bnd.p, z_bnd.data(), d_bnd.bytes, cudaMemcpyHostToDevice), "z bnd");
    ck(cudaMemcpy(d_ptrs.p, z_ptrs.data(), d_ptrs.bytes, cudaMemcpyHostToDevice), "z ptrs");
    iq::group_from_bounds(d_bnd.as<int32_t>(), E, d_scr.p, nullptr);
    iq::run(g, E, total, d_ptrs.as<const void*>(), d_scr.p, d_xa.p, d_src.as<int32_t>(), d_ha.p,
                   d_dm.as<float>(), nullptr, nullptr);
    ck(cudaDeviceSynchronize(), "all-empty group_from_bounds");
    iq::group(nullptr, 0, 2, E, d_ptrs.as<const void*>(), d_scr.p, nullptr, nullptr, nullptr, nullptr);
    int32_t zero_tot = -1;
    ck(cudaMemcpy(&zero_tot, iq::group_total_ptr(d_scr.p, E), 4, cudaMemcpyDeviceToHost), "zero group total");
    if (zero_tot != 0) {
        std::fprintf(stderr, "FAIL group(n_pairs=0) total=%d want=0\n", zero_tot);
        return false;
    }

    const bool ok = err.finite && err.max_rel < 5e-4;
    std::printf("  group_from_bounds (empty/null + 0,1,127,128,129,260): ha_fp64 max=%.2e%s\n", err.max_rel,
                ok ? "" : " [FAIL]");
    return ok;
}

// Check bitwise batch-width invariance (T = 1, 37, 129, 257) and row-position invariance (rows 0, 127, 128, 255).
bool check_invariance(int gu_type, int d_type, uint32_t seed) {
    const int n_embd = 512, n_ff = 256, E = 4, k = 2;
    const int widths[] = {1, 37, 129, 257};
    const int max_T = 257;
    const iq::Geom g = make_geom(gu_type, d_type, n_embd, n_ff, 7.0f);
    const size_t stride = (blob_bytes(g) + 255) & ~size_t(255);

    std::mt19937 rng(seed);
    std::vector<uint8_t> h_blobs((size_t) E * stride, 0);
    for (int e = 0; e < E; ++e) fill_blob(g, h_blobs.data() + (size_t) e * stride, rng);

    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> hx((size_t) max_T * n_embd);
    for (float& v : hx) v = nd(rng);

    DevBuf d_blobs(h_blobs.size()), d_x(hx.size() * 4);
    ck(cudaMemcpy(d_blobs.p, h_blobs.data(), d_blobs.bytes, cudaMemcpyHostToDevice), "inv blobs");
    ck(cudaMemcpy(d_x.p, hx.data(), d_x.bytes, cudaMemcpyHostToDevice), "inv x");
    std::vector<const void*> h_ptrs((size_t) E, nullptr);
    for (int e = 0; e < E; ++e) h_ptrs[(size_t) e] = (const uint8_t*) d_blobs.p + (size_t) e * stride;
    DevBuf d_ptrs((size_t) E * sizeof(const void*));
    ck(cudaMemcpy(d_ptrs.p, h_ptrs.data(), d_ptrs.bytes, cudaMemcpyHostToDevice), "inv ptrs");

    DevBuf d_xa(iq::act_bytes(max_T, n_embd));
    iq::quantize_act(d_x.as<float>(), max_T, n_embd, d_xa.p, nullptr);

    // 1. Batch-width invariance: token 0 routed to expert 1 inside batches of T = 1, 37, 129, 257.
    std::vector<float> baseline((size_t) n_embd);
    bool width_ok = true;
    for (int w_idx = 0; w_idx < 4; ++w_idx) {
        const int T = widths[w_idx];
        const int64_t np = (int64_t) T * k;
        std::vector<int32_t> h_ids((size_t) np);
        h_ids[0] = 1;
        h_ids[1] = 2;
        for (int t = 1; t < T; ++t) {
            h_ids[(size_t) t * k + 0] = (t % 2 == 0) ? 1 : (t % E);
            h_ids[(size_t) t * k + 1] = (t + 2) % E;
        }
        DevBuf d_ids((size_t) np * 4), d_scr(iq::group_bytes(np, E)), d_slot((size_t) np * 4), d_src((size_t) np * 4);
        DevBuf d_ha(iq::act_bytes(np, n_ff)), d_dm((size_t) np * n_embd * 4);
        ck(cudaMemcpy(d_ids.p, h_ids.data(), d_ids.bytes, cudaMemcpyHostToDevice), "inv ids");
        iq::group(d_ids.as<int32_t>(), np, k, E, d_ptrs.as<const void*>(), d_scr.p, d_slot.as<int32_t>(),
                  d_src.as<int32_t>(), nullptr, nullptr);
        iq::run(g, E, np, d_ptrs.as<const void*>(), d_scr.p, d_xa.p, d_src.as<int32_t>(), d_ha.p,
                       d_dm.as<float>(), nullptr, nullptr);
        ck(cudaDeviceSynchronize(), "inv width");
        int32_t slot0 = 0;
        ck(cudaMemcpy(&slot0, d_slot.p, 4, cudaMemcpyDeviceToHost), "inv slot0");
        std::vector<float> cur((size_t) n_embd);
        ck(cudaMemcpy(cur.data(), d_dm.as<float>() + (size_t) slot0 * n_embd, (size_t) n_embd * 4,
                      cudaMemcpyDeviceToHost),
           "inv row0");
        if (w_idx == 0) baseline = cur;
        else if (std::memcmp(cur.data(), baseline.data(), (size_t) n_embd * 4) != 0) width_ok = false;
    }

    // 2. Row-position invariance: token 0 placed at rows 0, 127, 128, 255 of expert 1 (260 total rows).
    const int R = 260;
    const int probe_rows[] = {0, 127, 128, 255};
    std::vector<int32_t> h_bnd = {0, 0, R, R, R};
    std::vector<int32_t> h_src((size_t) R);
    for (int i = 0; i < R; ++i) h_src[(size_t) i] = 1 + (i % (max_T - 1));
    for (int pr : probe_rows) h_src[(size_t) pr] = 0;
    DevBuf d_bnd(h_bnd.size() * 4), d_src(h_src.size() * 4), d_scr(iq::group_bytes(R, E));
    DevBuf d_ha(iq::act_bytes(R, n_ff)), d_dm((size_t) R * n_embd * 4);
    ck(cudaMemcpy(d_bnd.p, h_bnd.data(), d_bnd.bytes, cudaMemcpyHostToDevice), "pos bnd");
    ck(cudaMemcpy(d_src.p, h_src.data(), d_src.bytes, cudaMemcpyHostToDevice), "pos src");
    iq::group_from_bounds(d_bnd.as<int32_t>(), E, d_scr.p, nullptr);
    iq::run(g, E, R, d_ptrs.as<const void*>(), d_scr.p, d_xa.p, d_src.as<int32_t>(), d_ha.p,
                   d_dm.as<float>(), nullptr, nullptr);
    ck(cudaDeviceSynchronize(), "inv pos");
    std::vector<float> h_dm((size_t) R * n_embd);
    ck(cudaMemcpy(h_dm.data(), d_dm.p, d_dm.bytes, cudaMemcpyDeviceToHost), "pos dm");
    bool pos_ok = true;
    for (int pr : probe_rows)
        if (std::memcmp(h_dm.data() + (size_t) pr * n_embd, baseline.data(), (size_t) n_embd * 4) != 0) pos_ok = false;

    const bool ok = width_ok && pos_ok;
    std::printf("  invariance %-7s/%-7s: batch_width=%s row_pos=%s\n", type_name(gu_type), type_name(d_type),
                width_ok ? "bitwise" : "DIFFERS", pos_ok ? "bitwise" : "DIFFERS");
    return ok;
}

// Check (a) zero/subnormal activations (no NaN/Inf, exact zero below quant floor) and (b) +2-byte misaligned blobs.
bool check_edge_cases(uint32_t seed) {
    const int n_embd = 512, n_ff = 256;
    std::mt19937 rng(seed);
    bool sub_ok = true;
    const float vals[6] = {0.0f, -0.0f, 1e-40f, -1e-42f, 1e-36f, -1e-36f};
    const std::pair<int, int> sub_fmts[] = {{GGML_TYPE_Q2_K, GGML_TYPE_Q2_K}, {GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS}};
    for (const auto& [gu_t, d_t] : sub_fmts) {
        const int E = 2, T = 6;
        const iq::Geom g = make_geom(gu_t, d_t, n_embd, n_ff, 7.0f);
        const size_t stride = (blob_bytes(g) + 255) & ~size_t(255);
        std::vector<uint8_t> hb((size_t) E * stride, 0);
        for (int e = 0; e < E; ++e) fill_blob(g, hb.data() + (size_t) e * stride, rng);
        std::vector<float> hx((size_t) T * n_embd);
        for (int t = 0; t < T; ++t) std::fill_n(hx.data() + (size_t) t * n_embd, n_embd, vals[t]);
        const std::vector<int32_t> h_ids = {0, 1, 0, 1, 0, 1};
        DevBuf d_b(hb.size()), d_x(hx.size() * 4), d_ids(h_ids.size() * 4), d_ptrs((size_t) E * sizeof(void*));
        DevBuf d_xa(iq::act_bytes(T, n_embd)), d_scr(iq::group_bytes(T, E)), d_slot((size_t) T * 4), d_src((size_t) T * 4);
        DevBuf d_ha(iq::act_bytes(T, n_ff)), d_dm((size_t) T * n_embd * 4);
        const void* hp[2] = {d_b.p, d_b.as<uint8_t>() + stride};
        d_b.up(hb.data(), "edge b"); d_x.up(hx.data(), "edge x"); d_ids.up(h_ids.data(), "edge ids"); d_ptrs.up(hp, "edge ptrs");
        iq::quantize_act(d_x.as<float>(), T, n_embd, d_xa.p, nullptr);
        iq::group(d_ids.as<int32_t>(), T, 1, E, d_ptrs.as<const void*>(), d_scr.p, d_slot.as<int32_t>(), d_src.as<int32_t>(), nullptr, nullptr);
        iq::run(g, E, T, d_ptrs.as<const void*>(), d_scr.p, d_xa.p, d_src.as<int32_t>(), d_ha.p, d_dm.as<float>(), nullptr, nullptr);
        ck(cudaDeviceSynchronize(), "edge subnormal");
        std::vector<int32_t> h_slot((size_t) T);
        std::vector<float> h_dm((size_t) T * n_embd);
        d_slot.down(h_slot.data(), "edge slot"); d_dm.down(h_dm.data(), "edge dm");
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < n_embd; ++c) {
                const float v = h_dm[(size_t) h_slot[(size_t) t] * n_embd + c];
                if (!std::isfinite(v) || (t < 4 && v != 0.0f)) sub_ok = false;
            }
    }
    bool mis_ok = true;
    const std::pair<int, int> mis_fmts[] = {
        {GGML_TYPE_Q2_K, GGML_TYPE_Q2_K}, {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS}, {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_S}};
    for (const auto& [gu_t, d_t] : mis_fmts) {
        const int E = 3, T = 16, k = 2, np = T * k;
        const iq::Geom g = make_geom(gu_t, d_t, n_embd, n_ff, 7.0f);
        const size_t bb = blob_bytes(g), stride = (bb + 64 + 255) & ~size_t(255);
        std::vector<uint8_t> hb_a((size_t) E * stride, 0), hb_m((size_t) E * stride, 0xA5);
        for (int e = 0; e < E; ++e) {
            fill_blob(g, hb_a.data() + (size_t) e * stride, rng);
            std::memcpy(hb_m.data() + (size_t) e * stride + 18, hb_a.data() + (size_t) e * stride, bb);
        }
        std::normal_distribution<float> nd(0.0f, 1.2f);
        std::vector<float> hx((size_t) T * n_embd);
        for (float& v : hx) v = nd(rng);
        std::vector<int32_t> h_ids((size_t) np);
        for (int i = 0; i < np; ++i) h_ids[(size_t) i] = (i * 5 + 1) % E;
        DevBuf d_ba(hb_a.size()), d_bm(hb_m.size()), d_x(hx.size() * 4), d_ids(h_ids.size() * 4);
        DevBuf d_pa((size_t) E * sizeof(void*)), d_pm((size_t) E * sizeof(void*));
        DevBuf d_xa(iq::act_bytes(T, n_embd)), d_scr(iq::group_bytes(np, E)), d_slot((size_t) np * 4), d_src((size_t) np * 4);
        DevBuf d_ha(iq::act_bytes(np, n_ff)), d_dma((size_t) np * n_embd * 4), d_dmm((size_t) np * n_embd * 4);
        const void *hpa[3], *hpm[3];
        for (int e = 0; e < E; ++e) {
            hpa[e] = d_ba.as<uint8_t>() + (size_t) e * stride;
            hpm[e] = d_bm.as<uint8_t>() + (size_t) e * stride + 18;
        }
        d_ba.up(hb_a.data(), "mis ba"); d_bm.up(hb_m.data(), "mis bm"); d_x.up(hx.data(), "mis x");
        d_ids.up(h_ids.data(), "mis ids"); d_pa.up(hpa, "mis pa"); d_pm.up(hpm, "mis pm");
        iq::quantize_act(d_x.as<float>(), T, n_embd, d_xa.p, nullptr);
        iq::group(d_ids.as<int32_t>(), np, k, E, d_pa.as<const void*>(), d_scr.p, d_slot.as<int32_t>(), d_src.as<int32_t>(), nullptr, nullptr);
        iq::run(g, E, np, d_pa.as<const void*>(), d_scr.p, d_xa.p, d_src.as<int32_t>(), d_ha.p, d_dma.as<float>(), nullptr, nullptr);
        iq::run(g, E, np, d_pm.as<const void*>(), d_scr.p, d_xa.p, d_src.as<int32_t>(), d_ha.p, d_dmm.as<float>(), nullptr, nullptr);
        ck(cudaDeviceSynchronize(), "mis run");
        std::vector<float> oa((size_t) np * n_embd), om((size_t) np * n_embd);
        d_dma.down(oa.data(), "mis oa"); d_dmm.down(om.data(), "mis om");
        if (std::memcmp(oa.data(), om.data(), d_dma.bytes) != 0) mis_ok = false;
    }
    std::printf("  edge_cases: zero/subnormal=%s +2B_misaligned=%s\n", sub_ok ? "ok" : "FAIL",
                mis_ok ? "bitwise" : "DIFFERS");
    return sub_ok && mis_ok;
}

void run_bench() {
    const int n_embd = 5120, n_ff = 2304, E = 384, k = 8;
    const int ts[] = {512, 2048, 8192};
    const std::pair<int, int> fmts[] = {
        {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_S},     {GGML_TYPE_IQ1_S, GGML_TYPE_Q2_K},
        {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS}, {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS},
        {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS},   {GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_S},
        {GGML_TYPE_Q2_K, GGML_TYPE_Q2_K},       {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS},
        {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_S},
    };
    const int max_T = 8192;
    const int64_t max_pairs = (int64_t) max_T * k;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx((size_t) max_T * n_embd);
    for (float& v : hx) v = nd(rng);
    std::vector<int32_t> h_ids((size_t) max_pairs);
    for (int t = 0; t < max_T; ++t) {
        const int base = (t * 29) % E;
        for (int s = 0; s < k; ++s) h_ids[(size_t) t * k + s] = (base + s * 47) % E;
    }

    DevBuf d_x(hx.size() * 4), d_ids(h_ids.size() * 4);
    ck(cudaMemcpy(d_x.p, hx.data(), d_x.bytes, cudaMemcpyHostToDevice), "bench x");
    ck(cudaMemcpy(d_ids.p, h_ids.data(), d_ids.bytes, cudaMemcpyHostToDevice), "bench ids");

    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");
    mmq::Context ctx;

    std::printf("\n=== moe_iq vs moe_mmq ABBA bench (E=%d, k=%d, n_embd=%d, n_ff=%d) ===\n", E, k, n_embd, n_ff);
    std::printf("  FLOPs = 6 * T * k * n_embd * n_ff; Bytes = active_E * blob_bytes + act(T,n_embd) + 2*act(T*k,n_ff) + 4*T*k*n_embd\n");
    std::printf("%-16s %5s | %8s %8s %7s %7s | %8s %8s %7s | %7s\n", "format", "T", "iq_B1 us", "iq_B2 us", "GB/s",
                "TFLOP/s", "mmq_A1", "mmq_A2", "TFLOP/s", "speedup");

    for (const auto& [gu_t, d_t] : fmts) {
        const iq::Geom g = make_geom(gu_t, d_t, n_embd, n_ff, 7.0f);
        const size_t bb = blob_bytes(g);
        const size_t stride = (bb + 255) & ~size_t(255);
        DevBuf d_blobs((size_t) E * stride);
        // Fill one template blob on host and replicate across E experts to keep setup fast.
        std::vector<uint8_t> one(stride, 0);
        fill_blob(g, one.data(), rng);
        for (int e = 0; e < E; ++e)
            ck(cudaMemcpy(d_blobs.as<uint8_t>() + (size_t) e * stride, one.data(), stride, cudaMemcpyHostToDevice),
               "bench blob");

        std::vector<const void*> h_ptrs((size_t) E, nullptr);
        std::vector<const void*> h_wgu((size_t) E), h_wdn((size_t) E);
        for (int e = 0; e < E; ++e) {
            const uint8_t* ptr = d_blobs.as<uint8_t>() + (size_t) e * stride;
            h_ptrs[(size_t) e] = ptr;
            h_wgu[(size_t) e] = ptr;
            h_wdn[(size_t) e] = ptr + g.down_off;
        }
        DevBuf d_ptrs((size_t) E * sizeof(const void*));
        DevBuf d_wgu((size_t) E * sizeof(void*)), d_wdn((size_t) E * sizeof(void*));
        ck(cudaMemcpy(d_ptrs.p, h_ptrs.data(), d_ptrs.bytes, cudaMemcpyHostToDevice), "bench ptrs");
        ck(cudaMemcpy(d_wgu.p, h_wgu.data(), d_wgu.bytes, cudaMemcpyHostToDevice), "bench wgu");
        ck(cudaMemcpy(d_wdn.p, h_wdn.data(), d_wdn.bytes, cudaMemcpyHostToDevice), "bench wdn");

        DevBuf d_xa(iq::act_bytes(max_T, n_embd)), d_scr(iq::group_bytes(max_pairs, E));
        DevBuf d_slot((size_t) max_pairs * 4), d_src((size_t) max_pairs * 4);
        DevBuf d_ha(iq::act_bytes(max_pairs, n_ff)), d_dm((size_t) max_pairs * n_embd * 4);

        const int64_t mmq_chunk = 16384;
        DevBuf dm_xq_tok(mmq::q8_bytes(max_T, n_embd)), dm_xq1(mmq::q8_bytes(mmq_chunk, n_embd));
        DevBuf dm_xq2(mmq::q8_bytes(mmq_chunk, n_ff)), dm_gu((size_t) mmq_chunk * 2 * n_ff * 4);
        DevBuf dm_id((size_t) max_pairs * 4);
        mmq::iota(dm_id.as<int32_t>(), max_pairs, nullptr);
        mmq::load(gu_t, 2 * n_ff, true);
        mmq::load(d_t, n_embd, true);

        for (int T : ts) {
            const int64_t np = (int64_t) T * k;
            const int iters = (T >= 4096) ? 10 : 20;

            auto run_iq = [&]() {
                iq::quantize_act(d_x.as<float>(), T, n_embd, d_xa.p, nullptr);
                iq::group(d_ids.as<int32_t>(), np, k, E, d_ptrs.as<const void*>(), d_scr.p, d_slot.as<int32_t>(),
                          d_src.as<int32_t>(), nullptr, nullptr);
                iq::run(g, E, np, d_ptrs.as<const void*>(), d_scr.p, d_xa.p, d_src.as<int32_t>(), d_ha.p,
                               d_dm.as<float>(), nullptr, nullptr);
            };
            auto time_us = [&](auto&& fn, const char* tag) {
                fn();
                ck(cudaDeviceSynchronize(), tag);
                ck(cudaEventRecord(ev0), "ev0");
                for (int it = 0; it < iters; ++it) fn();
                ck(cudaEventRecord(ev1), "ev1");
                ck(cudaEventSynchronize(ev1), tag);
                float ms = 0.0f;
                ck(cudaEventElapsedTime(&ms, ev0, ev1), tag);
                return (double) ms * 1000.0 / iters;
            };

            // Build host-grouped bounds/tok for MMQ (in 32-expert launches matching prefill_ffn).
            std::vector<std::vector<int32_t>> by((size_t) E);
            for (int64_t i = 0; i < np; ++i) by[(size_t) h_ids[(size_t) i]].push_back((int32_t) (i / k));
            std::vector<int32_t> all_tok;
            all_tok.reserve((size_t) np);
            struct Batch {
                int e0, nb;
                int64_t pos, rows, max_r;
                size_t bnd_off;
            };
            std::vector<Batch> batches;
            std::vector<int32_t> all_bnd;
            int64_t pos = 0;
            for (int e0 = 0; e0 < E;) {
                int nb = 0;
                int64_t rows = 0, max_r = 0;
                const size_t bo = all_bnd.size();
                all_bnd.push_back(0);
                while (e0 + nb < E && nb < 32) {
                    const int64_t c = (int64_t) by[(size_t) (e0 + nb)].size();
                    if (nb > 0 && rows + c > mmq_chunk) break;
                    for (int32_t tk : by[(size_t) (e0 + nb)]) all_tok.push_back(tk);
                    rows += c;
                    max_r = std::max(max_r, c);
                    all_bnd.push_back((int32_t) rows);
                    ++nb;
                }
                if (rows > 0) batches.push_back({e0, nb, pos, rows, max_r, bo});
                pos += rows;
                e0 += nb;
            }
            DevBuf dm_tok(all_tok.size() * 4), dm_bnd(all_bnd.size() * 4);
            ck(cudaMemcpy(dm_tok.p, all_tok.data(), dm_tok.bytes, cudaMemcpyHostToDevice), "mmq btok");
            ck(cudaMemcpy(dm_bnd.p, all_bnd.data(), dm_bnd.bytes, cudaMemcpyHostToDevice), "mmq bbnd");

            auto run_mmq = [&]() {
                mmq::quantize(d_x.as<float>(), nullptr, dm_xq_tok.p, gu_t, n_embd, n_embd, T, nullptr);
                for (const Batch& b : batches) {
                    mmq::gather_q8(dm_xq_tok.p, T, dm_tok.as<int32_t>() + b.pos, dm_xq1.p, b.rows, n_embd, nullptr);
                    mmq::Product pgu;
                    pgu.w_ptrs = d_wgu.as<const void*>() + b.e0;
                    pgu.type = gu_t;
                    pgu.w_rows = 2 * n_ff;
                    pgu.w_cols = n_embd;
                    pgu.n = b.nb;
                    pgu.xq = dm_xq1.p;
                    pgu.bounds = dm_bnd.as<int32_t>() + b.bnd_off;
                    pgu.ids = dm_id.as<int32_t>();
                    pgu.total_rows = b.rows;
                    pgu.max_rows = b.max_r;
                    pgu.dst = dm_gu.as<float>();
                    pgu.ld_dst = 2 * n_ff;
                    ctx.run(pgu, nullptr);
                    mmq::swiglu_clamped_quantize(dm_gu.as<float>(), nullptr, dm_xq2.p, d_t, b.rows, n_ff, 7.0f,
                                                 nullptr);
                    mmq::Product pdn;
                    pdn.w_ptrs = d_wdn.as<const void*>() + b.e0;
                    pdn.type = d_t;
                    pdn.w_rows = n_embd;
                    pdn.w_cols = n_ff;
                    pdn.n = b.nb;
                    pdn.xq = dm_xq2.p;
                    pdn.bounds = dm_bnd.as<int32_t>() + b.bnd_off;
                    pdn.ids = dm_id.as<int32_t>() + b.pos;
                    pdn.total_rows = b.rows;
                    pdn.max_rows = b.max_r;
                    pdn.dst = d_dm.as<float>();
                    pdn.ld_dst = n_embd;
                    ctx.run(pdn, nullptr);
                }
            };
            const double a1 = time_us(run_mmq, "mmq A1");
            const double b1 = time_us(run_iq, "iq B1");
            const double b2 = time_us(run_iq, "iq B2");
            const double a2 = time_us(run_mmq, "mmq A2");
            const double us_mmq = 0.5 * (a1 + a2), us_iq = 0.5 * (b1 + b2);
            int active_e = 0;
            for (int e = 0; e < E; ++e) active_e += !by[(size_t) e].empty();
            const double flops = 6.0 * (double) np * (double) n_embd * (double) n_ff;
            const double bytes = (double) active_e * (double) bb + (double) iq::act_bytes(T, n_embd) +
                                 2.0 * (double) iq::act_bytes(np, n_ff) + (double) np * (double) n_embd * 4.0;
            char label[32];
            std::snprintf(label, sizeof(label), "%s/%s", type_name(gu_t), type_name(d_t));
            std::printf("%-16s %5d | %8.1f %8.1f %7.1f %7.1f | %8.1f %8.1f %7.1f | %6.2fx\n", label, T, b1, b2,
                        bytes / (us_iq * 1e3), flops / (us_iq * 1e6), a1, a2, flops / (us_mmq * 1e6), us_mmq / us_iq);
        }
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("moe_iq_test: no CUDA device, skipping\n");
        return 77;
    }
    if (!iq::supported(GGML_TYPE_IQ1_S, GGML_TYPE_Q2_K, 512, 256)) {
        std::printf("moe_iq_test: device does not support prefill::iq (requires sm_80+), skipping\n");
        return 77;
    }

    std::printf("=== moe_iq correctness (all 7 formats + mixed + clamp/unclamped) ===\n");
    const std::pair<int, int> cases[] = {
        {GGML_TYPE_Q2_K, GGML_TYPE_Q2_K},       {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_S},
        {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS}, {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS},
        {GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_S},     {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS},
        {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_S},     {GGML_TYPE_IQ1_S, GGML_TYPE_Q2_K},
        {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS}, {GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_S},
        {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_S},
    };
    uint32_t seed = 100;
    for (const auto& [gu_t, d_t] : cases) {
        if (!check_format_pair(gu_t, d_t, 0.0f, seed++)) ++g_fail;
        if (!check_format_pair(gu_t, d_t, 7.0f, seed++)) ++g_fail;
    }

    std::printf("=== moe_iq real-model geometry (5120x2304, E=4, T=16) ===\n");
    if (!check_format_pair(GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, 7.0f, seed++, 5120, 2304, 4, 16)) ++g_fail;
    if (!check_format_pair(GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S, 0.0f, seed++, 5120, 2304, 4, 16)) ++g_fail;

    std::printf("=== moe_iq group_from_bounds, invariance & edge cases ===\n");
    if (!check_group_from_bounds()) ++g_fail;
    const std::pair<int, int> inv_cases[] = {
        {GGML_TYPE_IQ1_S, GGML_TYPE_Q2_K},       {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS},
        {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_S},     {GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_S},
    };
    for (const auto& [gu_t, d_t] : inv_cases)
        if (!check_invariance(gu_t, d_t, seed++)) ++g_fail;
    if (!check_edge_cases(seed++)) ++g_fail;

    if (bench && g_fail == 0) run_bench();

    if (g_fail > 0) {
        std::fprintf(stderr, "moe_iq_test: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("moe_iq_test: ok\n");
    return 0;
}
