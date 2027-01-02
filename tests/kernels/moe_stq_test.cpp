// tests/kernels/moe_stq_test.cpp - parity, 32-bit row/batch invariance, and untied/edge-geometry checks for
// basalt::prefill::stq (fused on-the-fly PAIR1 inner-basis FP16->FP16 block-MMA MoE prefill).
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/prefill/moe_stq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

#define CK(expr)                                                                                              \
    do {                                                                                                      \
        const cudaError_t _e = (expr);                                                                        \
        if (_e != cudaSuccess) {                                                                              \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));    \
            std::exit(1);                                                                                     \
        }                                                                                                     \
    } while (0)

int type_for(int n, int win) {
    if (win == 18) return basalt::kernels::cpu::kStqPairW18TypeBase + (n - 44) / 2;
    return basalt::kernels::cpu::stq_pair_type_from_n(n);
}

void fwht128_f64(double* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double s = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

float fp16_to_f32(uint16_t bits) {
    const uint32_t s = (uint32_t) (bits >> 15) << 31;
    const uint32_t e = (bits >> 10) & 0x1fu;
    const uint32_t m = bits & 0x3ffu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            uint32_t em = m;
            int shift = 127 - 14;
            while ((em & 0x400u) == 0) { em <<= 1; --shift; }
            em &= 0x3ffu;
            f = s | ((uint32_t) shift << 23) | (em << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

uint16_t f32_to_fp16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint16_t sign = (uint16_t) ((u >> 16) & 0x8000u);
    const uint32_t exp = (u >> 23) & 0xffu;
    const uint32_t mant = u & 0x7fffffu;
    if (exp == 0xffu) return (uint16_t) (sign | 0x7c00u | (mant ? 0x0200u : 0u));
    const int e = (int) exp - 127 + 15;
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return sign;
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - e;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t res = m >> shift;
        if (rem > half_bit || (rem == half_bit && (res & 1u))) ++res;
        return (uint16_t) (sign | res);
    }
    const uint32_t rem = mant & 0x1fffu;
    uint32_t res = ((uint32_t) e << 10) | (mant >> 13);
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
    return (uint16_t) (sign | res);
}

void replaced_f16_ref(int gu_type, int d_type, int n_embd, int n_ff, const uint8_t* d_blob, const float* h_x,
                      const int32_t* h_src, int rows, float swiglu_limit, cudaStream_t st, std::vector<double>& y_out) {
    const auto L = basalt::kernels::exl3_expert_layout(gu_type, d_type, n_embd, n_ff);
    uint16_t *d_gu = nullptr, *d_dn = nullptr;
    const size_t gu_n = (size_t) 2 * (size_t) n_ff * (size_t) n_embd;
    const size_t dn_n = (size_t) n_embd * (size_t) n_ff;
    CK(cudaMalloc(&d_gu, gu_n * sizeof(uint16_t)));
    CK(cudaMalloc(&d_dn, dn_n * sizeof(uint16_t)));
    basalt::kernels::exl3_dequant_gu_f16(L, d_blob, d_gu, st);
    basalt::kernels::exl3_dequant_down_f16(L, d_blob, d_dn, st);
    CK(cudaStreamSynchronize(st));
    std::vector<uint16_t> h_gu(gu_n), h_dn(dn_n);
    CK(cudaMemcpy(h_gu.data(), d_gu, gu_n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_dn.data(), d_dn, dn_n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    cudaFree(d_gu);
    cudaFree(d_dn);

    y_out.assign((size_t) rows * (size_t) n_embd, 0.0);
    std::vector<float> h_mid((size_t) n_ff);
    for (int t = 0; t < rows; ++t) {
        const float* xt = h_x + (size_t) h_src[t] * (size_t) n_embd;
        for (int r = 0; r < n_ff; ++r) {
            float g = 0.0f, u = 0.0f;
            const uint16_t* wg = h_gu.data() + (size_t) (2 * r) * (size_t) n_embd;
            const uint16_t* wu = h_gu.data() + (size_t) (2 * r + 1) * (size_t) n_embd;
            for (int c = 0; c < n_embd; ++c) {
                const float xh = fp16_to_f32(f32_to_fp16(xt[c]));
                g += fp16_to_f32(wg[c]) * xh;
                u += fp16_to_f32(wu[c]) * xh;
            }
            if (swiglu_limit > 0.0f) {
                g = std::min(g, swiglu_limit);
                u = std::min(std::max(u, -swiglu_limit), swiglu_limit);
            }
            h_mid[r] = fp16_to_f32(f32_to_fp16((g / (1.0f + std::exp(-g))) * u));
        }
        for (int r = 0; r < n_embd; ++r) {
            float acc = 0.0f;
            const uint16_t* wd = h_dn.data() + (size_t) r * (size_t) n_ff;
            for (int c = 0; c < n_ff; ++c) acc += fp16_to_f32(wd[c]) * h_mid[c];
            y_out[(size_t) t * (size_t) n_embd + (size_t) r] = (double) acc;
        }
    }
}

void dequant_pair1_cpu_f64(int type, const uint8_t* w, const uint16_t* suh, const uint16_t* svh, int n_in, int n_out,
                           std::vector<double>& W) {
    std::vector<float> inner((size_t) n_out * (size_t) n_in);
    basalt::kernels::cpu::stq_dequant_inner(type, w, n_in, n_out, inner.data());
    W.resize((size_t) n_out * (size_t) n_in);
    for (size_t i = 0; i < inner.size(); ++i) W[i] = (double) inner[i];
    for (int r = 0; r < n_out; ++r)
        for (int b = 0; b < n_in; b += 128) fwht128_f64(&W[(size_t) r * (size_t) n_in + (size_t) b]);
    double col[128];
    for (int b = 0; b < n_out; b += 128) {
        for (int c = 0; c < n_in; ++c) {
            for (int r = 0; r < 128; ++r) col[r] = W[(size_t) (b + r) * (size_t) n_in + (size_t) c];
            fwht128_f64(col);
            for (int r = 0; r < 128; ++r) W[(size_t) (b + r) * (size_t) n_in + (size_t) c] = col[r];
        }
    }
    for (int r = 0; r < n_out; ++r) {
        const double sv = (double) fp16_to_f32(svh[r]);
        for (int c = 0; c < n_in; ++c) W[(size_t) r * (size_t) n_in + (size_t) c] *= (double) fp16_to_f32(suh[c]) * sv;
    }
}

void make_blob(int g_type, int u_type, int d_type, int n_embd, int n_ff, std::vector<uint8_t>& blob, uint64_t seed) {
    namespace cpu = basalt::kernels::cpu;
    const size_t gb = cpu::stq_pair_matrix_bytes(g_type, n_embd, n_ff);
    const size_t ub = cpu::stq_pair_matrix_bytes(u_type, n_embd, n_ff);
    const size_t db = cpu::stq_pair_matrix_bytes(d_type, n_ff, n_embd);
    const size_t vb = cpu::stq_pair_vec_bytes(n_embd, n_ff);
    const size_t vec_off = gb + ub + db;
    blob.resize(vec_off + vb);
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i < vec_off; ++i) blob[i] = (uint8_t) (rng() & 0xffu);
    std::uniform_real_distribution<float> dist(-0.18f, 0.18f);
    uint16_t* vec = reinterpret_cast<uint16_t*>(blob.data() + vec_off);
    for (size_t i = 0; i < vb / 2; ++i) {
        float v = dist(rng);
        if (std::fabs(v) < 0.03f) v = (v >= 0.f ? 0.05f : -0.05f);
        vec[i] = f32_to_fp16(v);
    }
}

void cpu_ref_f64(int g_type, int u_type, int d_type, int n_embd, int n_ff, const uint8_t* blob, const float* x,
                 const int32_t* src_ids, int rows, float swiglu_limit, float gate_softcap, float up_softcap,
                 std::vector<double>& y_out, std::vector<double>& h_out) {
    namespace cpu = basalt::kernels::cpu;
    const size_t gb = cpu::stq_pair_matrix_bytes(g_type, n_embd, n_ff);
    const size_t ub = cpu::stq_pair_matrix_bytes(u_type, n_embd, n_ff);
    const size_t db = cpu::stq_pair_matrix_bytes(d_type, n_ff, n_embd);
    const uint16_t* vec = reinterpret_cast<const uint16_t*>(blob + gb + ub + db);
    std::vector<double> Wg, Wu, Wd;
    dequant_pair1_cpu_f64(g_type, blob, vec, vec + n_embd, n_embd, n_ff, Wg);
    dequant_pair1_cpu_f64(u_type, blob + gb, vec + n_embd + n_ff, vec + 2 * n_embd + n_ff, n_embd, n_ff, Wu);
    dequant_pair1_cpu_f64(d_type, blob + gb + ub, vec + 2 * (n_embd + n_ff), vec + 2 * (n_embd + n_ff) + n_ff, n_ff,
                          n_embd, Wd);
    y_out.assign((size_t) rows * (size_t) n_embd, 0.0);
    h_out.assign((size_t) rows * (size_t) n_ff, 0.0);
    for (int t = 0; t < rows; ++t) {
        const float* xt = x + (size_t) src_ids[t] * (size_t) n_embd;
        for (int r = 0; r < n_ff; ++r) {
            double g = 0.0, u = 0.0;
            for (int c = 0; c < n_embd; ++c) {
                const double xv = (double) xt[c];
                g += Wg[(size_t) r * (size_t) n_embd + (size_t) c] * xv;
                u += Wu[(size_t) r * (size_t) n_embd + (size_t) c] * xv;
            }
            if (gate_softcap > 0.0f) {
                const double sg = (double) gate_softcap * std::tanh(g / (double) gate_softcap) / (1.0 + std::exp(-g));
                const double su = up_softcap > 0.0f ? ((double) up_softcap * std::tanh(u / (double) up_softcap)) : u;
                h_out[(size_t) t * (size_t) n_ff + (size_t) r] = sg * su;
            } else {
                if (swiglu_limit > 0.0f) {
                    g = std::min(g, (double) swiglu_limit);
                    u = std::min(std::max(u, -(double) swiglu_limit), (double) swiglu_limit);
                }
                h_out[(size_t) t * (size_t) n_ff + (size_t) r] = (g / (1.0 + std::exp(-g))) * u;
            }
        }
        for (int r = 0; r < n_embd; ++r) {
            double acc = 0.0;
            for (int c = 0; c < n_ff; ++c)
                acc += Wd[(size_t) r * (size_t) n_ff + (size_t) c] * h_out[(size_t) t * (size_t) n_ff + (size_t) c];
            y_out[(size_t) t * (size_t) n_embd + (size_t) r] = acc;
        }
    }
}

struct Err {
    double max_abs = 0.0, rms_rel = 0.0;
};

Err calc_err(const float* got, const double* ref, size_t n) {
    Err e{};
    double se2 = 0.0, sr2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double) got[i] - ref[i]);
        e.max_abs = std::max(e.max_abs, d);
        se2 += d * d;
        sr2 += ref[i] * ref[i];
    }
    e.rms_rel = std::sqrt(se2 / (double) n) / std::max(std::sqrt(sr2 / (double) n), 1e-12);
    return e;
}

bool check_parity_case(const char* name, int g_type, int u_type, int d_type, int n_embd, int n_ff, int ne,
                       float swiglu_limit, bool capture_h, cudaStream_t st, float gate_softcap = 0.0f,
                       float up_softcap = 0.0f) {
    std::mt19937 rng(1337u + (uint32_t) (g_type + u_type + d_type + n_embd));
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_x((size_t) ne * (size_t) n_embd);
    for (float& v : h_x) v = nd(rng);
    for (int t = 0; t < ne; ++t) h_x[(size_t) t * (size_t) n_embd + 13] *= 16.0f;
    std::vector<int32_t> h_src(ne);
    for (int i = 0; i < ne; ++i) h_src[i] = (ne - 1) - i;

    std::vector<uint8_t> h_blob;
    make_blob(g_type, u_type, d_type, n_embd, n_ff, h_blob, 5000u + (uint64_t) (g_type * 13 + d_type));

    std::vector<double> ref_y, ref_h;
    cpu_ref_f64(g_type, u_type, d_type, n_embd, n_ff, h_blob.data(), h_x.data(), h_src.data(), ne, swiglu_limit,
                gate_softcap, up_softcap, ref_y, ref_h);

    uint8_t* d_blob = nullptr;
    float *d_x = nullptr, *d_dm = nullptr, *d_h = nullptr;
    int32_t* d_src = nullptr;
    void* d_sc = nullptr;
    const size_t sc_bytes = basalt::prefill::stq::scratch_bytes(std::max(ne, 64), 4, n_embd, n_ff);
    CK(cudaMalloc(&d_blob, h_blob.size()));
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMalloc(&d_dm, (size_t) ne * (size_t) n_embd * sizeof(float)));
    if (capture_h) CK(cudaMalloc(&d_h, (size_t) ne * (size_t) n_ff * sizeof(float)));
    CK(cudaMalloc(&d_src, (size_t) ne * sizeof(int32_t)));
    CK(cudaMalloc(&d_sc, sc_bytes));
    CK(cudaMemcpy(d_blob, h_blob.data(), h_blob.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_src, h_src.data(), (size_t) ne * sizeof(int32_t), cudaMemcpyHostToDevice));

    basalt::prefill::stq::Batch batch;
    batch.n = 1;
    batch.ex[0] = basalt::prefill::stq::make_expert(g_type, u_type, d_type, n_embd, n_ff, d_blob);
    batch.row0[0] = 0;
    batch.n_rows[0] = ne;

    basalt::prefill::stq::RunArgs args;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.cap_rows = std::max(ne, 64);
    args.max_group = 4;
    args.x = d_x;
    args.src_ids = d_src;
    args.dm = d_dm;
    args.h_out = d_h;
    args.scratch = d_sc;
    args.swiglu_limit = swiglu_limit;
    args.gate_softcap = gate_softcap;
    args.up_softcap = up_softcap;

    basalt::prefill::stq::run(batch, args, st);
    CK(cudaStreamSynchronize(st));

    std::vector<float> got_y((size_t) ne * (size_t) n_embd);
    CK(cudaMemcpy(got_y.data(), d_dm, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const Err ey = calc_err(got_y.data(), ref_y.data(), ref_y.size());
    bool ok = ey.rms_rel < 2e-3;
    std::printf("  %-30s (%dx%d ne=%d) vs_f64: rms=%.2e max=%.2e", name, n_embd, n_ff, ne, ey.rms_rel, ey.max_abs);
    if (gate_softcap == 0.0f && g_type == u_type && basalt::kernels::exl3_expert_supported(g_type, d_type, n_embd, n_ff)) {
        std::vector<double> old_y;
        replaced_f16_ref(g_type, d_type, n_embd, n_ff, d_blob, h_x.data(), h_src.data(), ne, swiglu_limit, st, old_y);
        const Err eo = calc_err(got_y.data(), old_y.data(), old_y.size());
        std::printf(" | vs_old_f16: rms=%.2e max=%.2e", eo.rms_rel, eo.max_abs);
        if (!(eo.rms_rel < 2e-3)) ok = false;
    }
    if (capture_h) {
        std::vector<float> got_h((size_t) ne * (size_t) n_ff);
        CK(cudaMemcpy(got_h.data(), d_h, got_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const Err eh = calc_err(got_h.data(), ref_h.data(), ref_h.size());
        std::printf(" | h: rms=%.2e", eh.rms_rel);
        if (!(eh.rms_rel < 2e-3)) ok = false;
    }
    std::printf(" %s\n", ok ? "PASS" : "FAIL");

    cudaFree(d_blob);
    cudaFree(d_x);
    cudaFree(d_dm);
    if (d_h) cudaFree(d_h);
    cudaFree(d_src);
    cudaFree(d_sc);
    return ok;
}

bool check_row_invariance(cudaStream_t st) {
    const int N = 2048, FF = 512;
    const int ty_g = type_for(48, 18), ty_u = type_for(56, 16), ty_d = type_for(18, 16);
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_x((size_t) 140 * N);
    for (float& v : h_x) v = nd(rng);
    std::vector<uint8_t> h_blob;
    make_blob(ty_g, ty_u, ty_d, N, FF, h_blob, 8888u);

    uint8_t* d_blob = nullptr;
    float *d_x = nullptr, *d_dm = nullptr;
    int32_t* d_src = nullptr;
    void* d_sc = nullptr;
    const int cap = 256;
    const size_t sc_bytes = basalt::prefill::stq::scratch_bytes(cap, 4, N, FF);
    CK(cudaMalloc(&d_blob, h_blob.size()));
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMalloc(&d_dm, (size_t) cap * N * sizeof(float)));
    CK(cudaMalloc(&d_src, (size_t) cap * sizeof(int32_t)));
    CK(cudaMalloc(&d_sc, sc_bytes));
    CK(cudaMemcpy(d_blob, h_blob.data(), h_blob.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    basalt::prefill::stq::RunArgs args;
    args.n_embd = N;
    args.n_ff = FF;
    args.cap_rows = cap;
    args.max_group = 4;
    args.x = d_x;
    args.src_ids = d_src;
    args.dm = d_dm;
    args.scratch = d_sc;

    const auto ex = basalt::prefill::stq::make_expert(ty_g, ty_u, ty_d, N, FF, d_blob);
    const int32_t tok_probe = 11;
    CK(cudaMemcpy(d_src, &tok_probe, sizeof(int32_t), cudaMemcpyHostToDevice));
    basalt::prefill::stq::Batch b1;
    b1.n = 1;
    b1.ex[0] = ex;
    b1.row0[0] = 0;
    b1.n_rows[0] = 1;
    basalt::prefill::stq::run(b1, args, st);
    CK(cudaStreamSynchronize(st));
    std::vector<float> ref(N);
    CK(cudaMemcpy(ref.data(), d_dm, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost));

    const int widths[] = {1, 4, 8, 9, 16, 17, 20, 21, 32, 33, 40, 41, 64, 65, 128, 129, 193};
    int checks = 0, passed = 0;
    std::vector<int32_t> h_src(cap);
    std::vector<float> got(N);
    for (int w : widths) {
        for (int pos : {0, w / 2, w - 1}) {
            for (int i = 0; i < w; ++i) h_src[i] = (i == pos) ? tok_probe : ((i * 5 + 3) % 130);
            CK(cudaMemcpy(d_src, h_src.data(), (size_t) w * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemsetAsync(d_dm, 0, (size_t) w * N * sizeof(float), st));
            // Also include an empty expert at slot 0 and offset row0 > 0 to exercise multi-expert packing
            basalt::prefill::stq::Batch b;
            b.n = 2;
            b.ex[0] = ex;
            b.row0[0] = 0;
            b.n_rows[0] = 0;
            b.ex[1] = ex;
            b.row0[1] = 0;
            b.n_rows[1] = w;
            basalt::prefill::stq::run(b, args, st);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(got.data(), d_dm + (size_t) pos * N, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost));
            ++checks;
            if (std::memcmp(got.data(), ref.data(), (size_t) N * sizeof(float)) == 0) ++passed;
            else std::fprintf(stderr, "Row-invariance mismatch at w=%d pos=%d\n", w, pos);
        }
    }
    // Multi-slice invariance: split ne=193 into cap_rows=96 slices (96 + 96 + 1) and verify 0-ULP match at probe row 120
    {
        const int w = 193, pos = 120;
        for (int i = 0; i < w; ++i) h_src[i] = (i == pos) ? tok_probe : ((i * 5 + 3) % 130);
        CK(cudaMemcpy(d_src, h_src.data(), (size_t) w * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemsetAsync(d_dm, 0, (size_t) w * N * sizeof(float), st));
        basalt::prefill::stq::RunArgs sargs = args;
        sargs.cap_rows = 96;
        for (int r0 = 0; r0 < w; r0 += 96) {
            basalt::prefill::stq::Batch sb;
            sb.n = 1;
            sb.ex[0] = ex;
            sb.row0[0] = r0;
            sb.n_rows[0] = std::min(96, w - r0);
            basalt::prefill::stq::run(sb, sargs, st);
        }
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(got.data(), d_dm + (size_t) pos * N, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost));
        ++checks;
        if (std::memcmp(got.data(), ref.data(), (size_t) N * sizeof(float)) == 0) ++passed;
        else std::fprintf(stderr, "Multi-slice row-invariance mismatch at pos=%d\n", pos);
    }
    std::printf("  32-bit row/batch/slice invariance (WS8/16/32/64, ne=1..193): %d / %d PASS\n", passed, checks);
    cudaFree(d_blob);
    cudaFree(d_x);
    cudaFree(d_dm);
    cudaFree(d_src);
    cudaFree(d_sc);
    return passed == checks;
}

bool check_x_f16_parity(cudaStream_t st) {
    const int N = 2048, FF = 512;
    const int ty = type_for(48, 16);
    std::mt19937 rng(2027u);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    const int T = 96;
    std::vector<float> h_x((size_t) T * N), h_x_rt((size_t) T * N);
    std::vector<uint16_t> h_x16((size_t) T * N);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = nd(rng);
        h_x16[i] = f32_to_fp16(h_x[i]);
        h_x_rt[i] = fp16_to_f32(h_x16[i]);
    }
    std::vector<uint8_t> h_blob;
    make_blob(ty, ty, ty, N, FF, h_blob, 7777u);

    uint8_t* d_blob = nullptr;
    float *d_x_rt = nullptr, *d_dm_f32 = nullptr, *d_dm_f16 = nullptr;
    uint16_t* d_x16 = nullptr;
    int32_t* d_src = nullptr;
    void* d_sc = nullptr;
    const int cap = 96;
    CK(cudaMalloc(&d_blob, h_blob.size()));
    CK(cudaMalloc(&d_x_rt, h_x_rt.size() * sizeof(float)));
    CK(cudaMalloc(&d_x16, h_x16.size() * sizeof(uint16_t)));
    CK(cudaMalloc(&d_dm_f32, (size_t) cap * N * sizeof(float)));
    CK(cudaMalloc(&d_dm_f16, (size_t) cap * N * sizeof(float)));
    CK(cudaMalloc(&d_src, (size_t) cap * sizeof(int32_t)));
    CK(cudaMalloc(&d_sc, basalt::prefill::stq::scratch_bytes(cap, 4, N, FF)));
    CK(cudaMemcpy(d_blob, h_blob.data(), h_blob.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x_rt, h_x_rt.data(), h_x_rt.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x16, h_x16.data(), h_x16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    const auto ex = basalt::prefill::stq::make_expert(ty, ty, ty, N, FF, d_blob);
    bool ok = true;
    int bitwise_pass = 0, total_cases = 0;
    for (int ne : {1, 8, 16, 35, 65}) {
        std::vector<int32_t> h_src((size_t) ne);
        for (int i = 0; i < ne; ++i) h_src[(size_t) i] = (i * 7 + 3) % T;
        CK(cudaMemcpy(d_src, h_src.data(), (size_t) ne * sizeof(int32_t), cudaMemcpyHostToDevice));
        basalt::prefill::stq::Batch b;
        b.n = 1;
        b.ex[0] = ex;
        b.row0[0] = 0;
        b.n_rows[0] = ne;
        basalt::prefill::stq::RunArgs a;
        a.n_embd = N;
        a.n_ff = FF;
        a.cap_rows = cap;
        a.max_group = 4;
        a.src_ids = d_src;
        a.scratch = d_sc;
        a.swiglu_limit = 10.0f;

        a.x = d_x_rt;
        a.x_f16 = nullptr;
        a.dm = d_dm_f32;
        basalt::prefill::stq::run(b, a, st);

        a.x = nullptr;
        a.x_f16 = d_x16;
        a.dm = d_dm_f16;
        basalt::prefill::stq::run(b, a, st);
        CK(cudaStreamSynchronize(st));

        std::vector<float> got_rt((size_t) ne * N), got_16((size_t) ne * N);
        CK(cudaMemcpy(got_rt.data(), d_dm_f32, got_rt.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_16.data(), d_dm_f16, got_16.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ++total_cases;
        if (std::memcmp(got_rt.data(), got_16.data(), got_rt.size() * sizeof(float)) == 0) ++bitwise_pass;
        else {
            std::fprintf(stderr, "x_f16 bitwise mismatch at ne=%d\n", ne);
            ok = false;
        }
        if (ne == 35) {
            std::vector<double> ref_y, ref_h;
            cpu_ref_f64(ty, ty, ty, N, FF, h_blob.data(), h_x.data(), h_src.data(), ne, 10.0f, 0.0f, 0.0f, ref_y,
                        ref_h);
            const Err ey = calc_err(got_16.data(), ref_y.data(), ref_y.size());
            std::printf("  x_f16 vs f64 (2048x512 ne=35): rms=%.2e max=%.2e %s\n", ey.rms_rel, ey.max_abs,
                        ey.rms_rel < 2e-3 ? "PASS" : "FAIL");
            if (!(ey.rms_rel < 2e-3)) ok = false;
        }
    }
    std::printf("  x_f16 0-ULP bitwise parity vs fp16-rounded x (WS8/16/32/64): %d / %d %s\n", bitwise_pass,
                total_cases, bitwise_pass == total_cases ? "PASS" : "FAIL");
    cudaFree(d_blob);
    cudaFree(d_x_rt);
    cudaFree(d_x16);
    cudaFree(d_dm_f32);
    cudaFree(d_dm_f16);
    cudaFree(d_src);
    cudaFree(d_sc);
    return ok && bitwise_pass == total_cases;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 77;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 12) return 77;
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    bool ok = true;
    ok &= check_parity_case("Qwen4 W16 n=18 (Sub-24)", type_for(18, 16), type_for(18, 16), type_for(18, 16), 2048, 512,
                            16, 0.f, false, st);
    ok &= check_parity_case("Qwen4 W16 n=48", type_for(48, 16), type_for(48, 16), type_for(48, 16), 2048, 512, 35, 0.f,
                            true, st);
    ok &= check_parity_case("Qwen4 W16 n=56", type_for(56, 16), type_for(56, 16), type_for(56, 16), 2048, 512, 8, 0.f,
                            false, st);
    ok &= check_parity_case("Qwen4 W18 n=48", type_for(48, 18), type_for(48, 18), type_for(48, 18), 2048, 512, 24, 0.f,
                            false, st);
    ok &= check_parity_case("Qwen4 W18 n=56", type_for(56, 18), type_for(56, 18), type_for(56, 18), 2048, 512, 65, 0.f,
                            false, st);
    ok &= check_parity_case("Untied g=W16n48 u=W18n56 d=n18", type_for(48, 16), type_for(56, 18), type_for(18, 16),
                            2048, 512, 19, 7.0f, true, st);
    ok &= check_parity_case("Non-mult4 nb (640x384)", type_for(40, 16), type_for(48, 18), type_for(22, 16), 640, 384,
                            17, 0.f, true, st);
    ok &= check_parity_case("SiTU-GLU ERNIE (beta=4,25)", type_for(44, 16), type_for(44, 16), type_for(44, 16), 1024,
                            512, 23, 0.f, true, st, 4.0f, 25.0f);
    ok &= check_row_invariance(st);
    ok &= check_x_f16_parity(st);

    cudaStreamDestroy(st);
    return ok ? 0 : 1;
}
