// tests/kernels/cpu/tq_cpu_test.cpp - the trellis expert rows (TQK6 / TQK7, and TQ2_T), Basalt's own dot products.
//
//     build/tq_cpu_test [--print] [--bench]
//
// The scalar kernel is the reference; AVX2 and AVX-512 must reach it bit for bit (the weights are int16 and the dot
// is exact int32, so there is no rounding order to differ on).  A double reference that dequantizes the fp16
// codebook measures the state table's 2^-13 rounding, and the reference itself is the same arithmetic in double.
// Rows are random bytes with a valid fp16 scale per block on the model's geometry (n_embd 2560, n_ff 640), 1 to 8
// tokens, plus every code pinned to its extreme; rows must not depend on the token count or the row range.
// native_fmt must describe the types (row bytes, Q8_0 activations), and native_gu_rows / native_down_rows must reach
// the trellis kernels.  `--print` prints the frozen hashes; they are the scalar kernel's bits, which no ISA may
// change.
#include "basalt/ggml/ggml.h"
#include "basalt/ggml/ggml_common_tq.h"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/tq_cpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace ker = basalt::kernels;

namespace {

// The scalar kernel's bits for the fixture below, frozen: no ISA may change them.  Printed by --print.
constexpr uint64_t kHashGate = 0x6f6c4866f89b3e27ull, kHashUp = 0xfb1ef23c5979b556ull,
                   kHashDown = 0xbd3314a29179b200ull, kHashSwiglu = 0xa100d4524e7cb8faull;

constexpr int H = 2560, FF = 640, MAXT = cpu::MAXT;
constexpr int NB_H = H / 128, NB_FF = FF / 128;   // 20 and 5 trellis blocks per row

uint16_t ld16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

/// fp16 -> float, exact, subnormals included (the block scales and the Q8_0 activation scales)
float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0x1fu) bits = sign | 0x7f800000u | (man << 13);
    else if (exp != 0) bits = sign | ((exp + 112u) << 23) | (man << 13);
    else if (man == 0) bits = sign;
    else {
        const float m = (float) man * (1.0f / 16777216.0f);
        return sign ? -m : m;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

/// Random trellis rows of `kb` bits per step (mode 1 pins every byte to 0xff), each block's fp16 scale kept in a
/// small positive range so a row's dot is finite and well-scaled.
void fill_rows(uint8_t* p, size_t bytes, int kb, uint64_t seed, int mode) {
    std::mt19937_64 rng(seed);
    const size_t bs = 2 + 4 * (size_t) kb;
    for (size_t b = 0; b + bs <= bytes; b += bs) {
        for (size_t i = 2; i < bs; ++i) p[b + i] = mode == 1 ? 0xff : (uint8_t) (rng() & 0xff);
        const uint16_t d = (uint16_t) (0x2800 + (rng() & 0x7f));
        std::memcpy(p + b, &d, 2);
    }
}

/// The state of step t of a block, exactly as tq_states.hpp reads it, for the double reference.
uint32_t state_of(int kb, const uint8_t* qs, int t) {
    if (kb == 8) return ((uint32_t) qs[(t + 31) & 31] << 8 | qs[t]) & 0x7fffu;
    const int nb = 4 * kb, off = (31 - t) * kb, b = off >> 3;
    uint64_t stream;
    if (b + 4 <= nb) { std::memcpy(&stream, qs + b, 4); stream &= 0xffffffffu; stream >>= (off & 7); }
    else {
        uint32_t lo, hi;
        std::memcpy(&lo, qs + nb - 4, 4);
        std::memcpy(&hi, qs, 4);
        stream = ((uint64_t) hi << 32) | lo;
        stream >>= (off - 8 * (nb - 4));
    }
    return (uint32_t) stream & 0x7fffu;
}

/// One block's 128 weights in double from the fp16 codebook, times the block scale.
void block_weights(int kb, const uint8_t* blk, std::vector<double>& w) {
    const double d = (double) half_to_float(ld16(blk));
    for (int t = 0; t < 32; ++t) {
        const uint32_t x = state_of(kb, blk + 2, t) * 0x9e3779b1u;
        const uint32_t i0 = x >> 21, i1 = (x >> 10) & 2047u;
        w[4 * t + 0] = (double) half_to_float(tq_lut_f16[2 * i0]) * d;
        w[4 * t + 1] = (double) half_to_float(tq_lut_f16[2 * i0 + 1]) * d;
        w[4 * t + 2] = (double) half_to_float(tq_lut_f16[2 * i1]) * d;
        w[4 * t + 3] = (double) half_to_float(tq_lut_f16[2 * i1 + 1]) * d;
    }
}

/// Q8_0 activations from random floats, through ggml's own quantizer (the trellis dot's other side)
std::vector<uint8_t> act_q8(const std::vector<float>& x, int n) {
    std::vector<uint8_t> a((size_t) (n / 32) * 34);
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x.data(), a.data(), n);
    return a;
}

/// Value j of a Q8_0 activation, in double.
double act_value(const uint8_t* q8, int j) {
    const int b = j / 32;
    return (double) (int8_t) q8[2 + b * 34 + (j % 32)] * (double) half_to_float(ld16(q8 + b * 34));
}

/// The reference dot of one trellis row against Q8_0 activations, in double.
double dot_ref(int kb, const uint8_t* row, int n, const uint8_t* q8) {
    std::vector<double> w(128);
    double s = 0;
    for (int i = 0; i < n / 128; ++i) {
        block_weights(kb, row + (size_t) i * (2 + 4 * kb), w);
        for (int j = 0; j < 128; ++j) s += w[j] * act_value(q8, 128 * i + j);
    }
    return s;
}

struct Stats {
    double max_rel = 0, sum_sq = 0, n = 0;
    void add(double got, double want) {
        const double a = std::fabs(got - want);
        max_rel = std::max(max_rel, a / std::max(1e-3, std::fabs(want)));
        sum_sq += a * a;
        n += 1;
    }
};

uint64_t hash(const float* v, size_t n) {
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < n; ++i) {
        uint32_t b;
        std::memcpy(&b, &v[i], 4);
        h = (h ^ b) * 0x100000001b3ull;
    }
    return h;
}

/// One expert: `n_ff` gate rows and `n_ff` up rows of n_embd values, then n_embd down rows of n_ff values.
struct Expert {
    int gu_type = 145, d_type = 146;
    std::vector<uint8_t> blob;
    size_t gu_row = 0, up_off = 0, down_off = 0, d_row = 0;
};

void build_expert(Expert& e, int64_t n_embd, int64_t n_ff, uint64_t seed, int mode) {
    const int kb_g = cpu::tq_kbits(e.gu_type), kb_d = cpu::tq_kbits(e.d_type);
    e.gu_row = (size_t) (n_embd / 128) * (2 + 4 * kb_g);
    e.up_off = e.gu_row * (size_t) n_ff;
    e.down_off = 2 * e.up_off;
    e.d_row = (size_t) (n_ff / 128) * (2 + 4 * kb_d);
    e.blob.assign(e.down_off + e.d_row * (size_t) n_embd, 0);
    uint8_t* p = e.blob.data();
    fill_rows(p, e.up_off, kb_g, seed, mode);
    fill_rows(p + e.up_off, e.up_off, kb_g, seed + 1, mode);
    fill_rows(p + e.down_off, e.d_row * (size_t) n_embd, kb_d, seed + 2, mode);
}

int fail = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++fail;
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool print = argc > 1 && std::string(argv[1]) == "--print";
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";

    // ---- geometry: native_fmt must describe the trellis types without ggml's table ----
    cpu::NativeFmt f;
    std::string err;
    check(cpu::native_fmt(145, 146, H, FF, f, err), "native_fmt(145,146): " + err);
    check(f.gu_row == (size_t) NB_H * 26, "gu_row is 20 blocks of 26 bytes");
    check(f.d_row == (size_t) NB_FF * 30, "d_row is 5 blocks of 30 bytes");
    check(f.gu_act == GGML_TYPE_Q8_0 && f.d_act == GGML_TYPE_Q8_0, "trellis activations are Q8_0");
    check(f.bytes == 2 * f.gu_row * FF + f.d_row * H, "blob bytes");
    check(f.act_bytes == (size_t) (H / 32) * 34 && f.h_bytes == (size_t) (FF / 32) * 34, "activation sizes");
    cpu::NativeFmt mixed;
    check(cpu::native_fmt(145, 20, H, FF, mixed, err), "a trellis gate/up with an IQ4_NL down: " + err);
    check(mixed.d_row == ggml_row_size(GGML_TYPE_IQ4_NL, FF), "the IQ4_NL down keeps its own row size");
    cpu::NativeFmt bad;
    check(!cpu::native_fmt(145, 146, 2559, FF, bad, err) && err.find("whole blocks") != std::string::npos,
          "a row of 2559 values is refused: " + err);

    const cpu::TqIsa isa = cpu::tq_isa();
    std::printf("trellis cpu isa: %s\n", cpu::tq_isa_name(isa));

    Expert e;
    build_expert(e, H, FF, 12345, 0);
    std::vector<float> x(H), h(FF);
    std::mt19937_64 rng(999);
    for (int i = 0; i < H; ++i) x[i] = (float) ((double) rng() / 1e19 - 0.5) * 2.0f;
    for (int i = 0; i < FF; ++i) h[i] = (float) ((double) rng() / 1e19 - 0.5) * 2.0f;

    // ---- the kernels ----
    Stats sg, su, sd;
    for (int nt = 1; nt <= MAXT; ++nt) {
        std::vector<std::vector<uint8_t>> acts(nt), hq(nt);
        for (int t = 0; t < nt; ++t) { acts[t] = act_q8(x, H); hq[t] = act_q8(h, FF); }
        std::vector<const void*> pa(nt), ph(nt);
        for (int t = 0; t < nt; ++t) { pa[t] = acts[t].data(); ph[t] = hq[t].data(); }

        std::vector<float> ref_g(FF), ref_u(FF), ref_d(H);
        for (int r = 0; r < FF; ++r) {
            ref_g[r] = (float) dot_ref(6, e.blob.data() + (size_t) r * e.gu_row, H, acts[0].data());
            ref_u[r] = (float) dot_ref(6, e.blob.data() + e.up_off + (size_t) r * e.gu_row, H, acts[0].data());
        }
        for (int r = 0; r < H; ++r)
            ref_d[r] = (float) dot_ref(7, e.blob.data() + e.down_off + (size_t) r * e.d_row, FF, hq[0].data());

        for (cpu::TqIsa k : {cpu::TqIsa::scalar, cpu::TqIsa::avx2, cpu::TqIsa::avx512}) {
            if (!cpu::tq_isa_ok(k)) continue;
            std::vector<std::vector<float>> g(nt), u(nt), d(nt);
            std::vector<float*> pg(nt), pu(nt), pd(nt);
            for (int t = 0; t < nt; ++t) {
                g[t].assign(FF, 0.f); u[t].assign(FF, 0.f); d[t].assign(H, 0.f);
                pg[t] = g[t].data(); pu[t] = u[t].data(); pd[t] = d[t].data();
            }
            cpu::tq_rows(k, 145, e.blob.data(), e.gu_row, H, pa.data(), nt, pg.data(), 0, FF);
            cpu::tq_rows(k, 145, e.blob.data() + e.up_off, e.gu_row, H, pa.data(), nt, pu.data(), 0, FF);
            cpu::tq_rows(k, 146, e.blob.data() + e.down_off, e.d_row, FF, ph.data(), nt, pd.data(), 0, H);
            if (k == cpu::TqIsa::scalar) {
                for (int r = 0; r < FF; ++r) { sg.add(g[0][r], ref_g[r]); su.add(u[0][r], ref_u[r]); }
                for (int r = 0; r < H; ++r) sd.add(d[0][r], ref_d[r]);
            } else {
                std::vector<std::vector<float>> gs(nt), us(nt), ds(nt);
                std::vector<float*> pgs(nt), pus(nt), pds(nt);
                for (int t = 0; t < nt; ++t) {
                    gs[t].assign(FF, 0.f); us[t].assign(FF, 0.f); ds[t].assign(H, 0.f);
                    pgs[t] = gs[t].data(); pus[t] = us[t].data(); pds[t] = ds[t].data();
                }
                cpu::tq_rows(cpu::TqIsa::scalar, 145, e.blob.data(), e.gu_row, H, pa.data(), nt, pgs.data(), 0, FF);
                cpu::tq_rows(cpu::TqIsa::scalar, 145, e.blob.data() + e.up_off, e.gu_row, H, pa.data(), nt, pus.data(), 0, FF);
                cpu::tq_rows(cpu::TqIsa::scalar, 146, e.blob.data() + e.down_off, e.d_row, FF, ph.data(), nt, pds.data(), 0, H);
                check(gs == g && us == u && ds == d, std::string(cpu::tq_isa_name(k)) + " differs from scalar at nt=" +
                      std::to_string(nt));
            }
        }

        // splitting the row range must not change a bit (out[t] is a full-width row buffer; rows are absolute)
        std::vector<float> one(FF), lo(FF, 0.f), hi(FF, 0.f);
        float* p_one = one.data();
        float* p_lo = lo.data();
        float* p_hi = hi.data();
        std::vector<float*> v_one(1, p_one), v_lo(1, p_lo), v_hi(1, p_hi);
        cpu::tq_rows(isa, 145, e.blob.data(), e.gu_row, H, pa.data(), 1, v_one.data(), 0, FF);
        cpu::tq_rows(isa, 145, e.blob.data(), e.gu_row, H, pa.data(), 1, v_lo.data(), 0, FF / 2);
        cpu::tq_rows(isa, 145, e.blob.data(), e.gu_row, H, pa.data(), 1, v_hi.data(), FF / 2, FF);
        check(std::equal(one.begin(), one.begin() + FF / 2, lo.begin()) &&
              std::equal(one.begin() + FF / 2, one.end(), hi.begin() + FF / 2), "the row range changes the bits");
        // a row outside the range is untouched
        check(lo[FF / 2] == 0.f && hi[FF / 2 - 1] == 0.f, "rows outside the range were written");
    }
    std::printf("gate rows: max rel %.4f, RMS %.6f\n", sg.max_rel, std::sqrt(sg.sum_sq / sg.n));
    std::printf("up rows:   max rel %.4f, RMS %.6f\n", su.max_rel, std::sqrt(su.sum_sq / su.n));
    std::printf("down rows: max rel %.4f, RMS %.6f\n", sd.max_rel, std::sqrt(sd.sum_sq / sd.n));
    // The reference is the fp16 codebook in double; the kernels' only difference is the state table's 2^-13
    // rounding, and a random activation's magnitude makes the relative error of a near-zero row large.
    check(std::sqrt(sg.sum_sq / sg.n) < 1e-3 && std::sqrt(su.sum_sq / su.n) < 1e-3 &&
          std::sqrt(sd.sum_sq / sd.n) < 1e-3, "the kernels vs the double reference");

    // the state table against the fp16 codebook: the 2^-13 rounding, RMS 2.6e-5 of the codebook's std
    {
        const int16_t* tab = cpu::tq_state_table();
        double sq = 0, sum_sq = 0, mx = 0;
        for (uint32_t s = 0; s <= 0x7fffu; ++s) {
            const uint32_t x = s * 0x9e3779b1u;
            const uint32_t pts[2] = {x >> 21, (x >> 10) & 2047u};
            for (int h = 0; h < 2; ++h)
                for (int j = 0; j < 2; ++j) {
                    const double want = (double) half_to_float(tq_lut_f16[2 * pts[h] + j]);
                    const double got = (double) tab[4 * s + 2 * h + j] * (1.0 / 8192.0);
                    sq += (want - got) * (want - got);
                    sum_sq += want * want;
                    mx = std::max(mx, std::fabs(want - got));
                }
        }
        const double rms = std::sqrt(sq / 131072.0), stdv = std::sqrt(sum_sq / 131072.0);
        std::printf("state table: RMS %.6f (%.5f of the codebook std), max %.6f\n", rms, rms / stdv, mx);
        check(rms / stdv < 1e-4, "the state table's rounding is too coarse");
    }

    // ---- through NativeFmt: the dispatch must reach the trellis kernels ----
    {
        std::vector<uint8_t> a = act_q8(x, H), ah = act_q8(h, FF);
        const void* pa[1] = {a.data()};
        const void* ph[1] = {ah.data()};
        std::vector<float> ff(FF), out(H);
        float* pff[1] = {ff.data()};
        float* pout[1] = {out.data()};
        cpu::native_gu_rows(f, e.blob.data(), pa, 1, pff, 0, FF);
        cpu::native_down_rows(f, e.blob.data(), ph, 1, pout, 0, H);
        Stats sgu, sdn;
        for (int r = 0; r < FF; ++r) {
            const double g = dot_ref(6, e.blob.data() + (size_t) r * e.gu_row, H, a.data());
            const double u = dot_ref(6, e.blob.data() + e.up_off + (size_t) r * e.gu_row, H, a.data());
            sgu.add(ff[r], (g / (1.0 + std::exp(-g))) * u);
        }
        for (int r = 0; r < H; ++r) sdn.add(out[r], dot_ref(7, e.blob.data() + e.down_off + (size_t) r * e.d_row, FF, ah.data()));
        std::printf("SwiGLU rows: max rel %.4f, RMS %.6f; down rows: RMS %.6f\n", sgu.max_rel,
                    std::sqrt(sgu.sum_sq / sgu.n), std::sqrt(sdn.sum_sq / sdn.n));
        check(std::sqrt(sgu.sum_sq / sgu.n) < 1e-3 && std::sqrt(sdn.sum_sq / sdn.n) < 1e-3,
              "native_gu_rows / native_down_rows vs the reference");
        std::vector<uint8_t> qa(f.act_bytes), qh(f.h_bytes);
        cpu::native_quant_act(f, x.data(), qa.data());
        cpu::native_quant_h(f, h.data(), qh.data());
        check(qa == a, "native_quant_act for a trellis layer is not Q8_0");
        check(qh == ah, "native_quant_h for a trellis layer is not Q8_0");
    }

    // ---- every code pinned to its extreme ----
    {
        Expert e2;
        build_expert(e2, H, FF, 7, 1);
        std::vector<uint8_t> a = act_q8(x, H);
        const void* pa[1] = {a.data()};
        std::vector<float> g(FF), g2(FF);
        float* pg[1] = {g.data()};
        float* pg2[1] = {g2.data()};
        cpu::tq_rows(cpu::TqIsa::scalar, 145, e2.blob.data(), e2.gu_row, H, pa, 1, pg, 0, FF);
        cpu::tq_rows(isa, 145, e2.blob.data(), e2.gu_row, H, pa, 1, pg2, 0, FF);
        check(g == g2, "extreme codes: scalar and the chosen ISA differ");
        double mx = 0;
        for (int r = 0; r < FF; ++r) mx = std::max(mx, (double) std::fabs(g[r]));
        check(std::isfinite(mx) && mx > 0, "extreme codes produced no finite row");
    }

    // ---- TQ2_T: the same kernels over 34-byte blocks ----
    {
        Expert e3;
        e3.gu_type = 144;
        e3.d_type = 144;
        build_expert(e3, H, FF, 55, 0);
        std::vector<uint8_t> a = act_q8(x, H);
        const void* pa[1] = {a.data()};
        std::vector<float> g(FF);
        float* pg[1] = {g.data()};
        cpu::tq_rows(isa, 144, e3.blob.data(), e3.gu_row, H, pa, 1, pg, 0, FF);
        Stats st;
        for (int r = 0; r < FF; ++r) st.add(g[r], dot_ref(8, e3.blob.data() + (size_t) r * e3.gu_row, H, a.data()));
        std::printf("TQ2_T rows: max rel %.4f, RMS %.6f\n", st.max_rel, std::sqrt(st.sum_sq / st.n));
        check(std::sqrt(st.sum_sq / st.n) < 1e-3, "TQ2_T against the double reference");
    }

    if (bench) {
        std::vector<uint8_t> a = act_q8(x, H);
        const void* pa[1] = {a.data()};
        std::vector<float> g(FF);
        float* pg[1] = {g.data()};
        for (cpu::TqIsa k : {cpu::TqIsa::scalar, cpu::TqIsa::avx2, cpu::TqIsa::avx512}) {
            if (!cpu::tq_isa_ok(k)) continue;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 20; ++i) cpu::tq_rows(k, 145, e.blob.data(), e.gu_row, H, pa, 1, pg, 0, FF);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20;
            std::printf("%s: %.2f ms per expert's gate rows (%.2f GB/s of blob)\n", cpu::tq_isa_name(k), ms,
                        (double) e.up_off / (ms / 1000.0) / 1e9);
        }
    }

    // ---- frozen hashes: one token's rows, bits no ISA may change ----
    {
        std::vector<uint8_t> a = act_q8(x, H), ah = act_q8(h, FF);
        const void* pa[1] = {a.data()};
        const void* ph[1] = {ah.data()};
        std::vector<float> g(FF), u(FF), d(H), ff(FF);
        float* pg[1] = {g.data()};
        float* pu[1] = {u.data()};
        float* pd[1] = {d.data()};
        float* pff[1] = {ff.data()};
        cpu::tq_rows(cpu::TqIsa::scalar, 145, e.blob.data(), e.gu_row, H, pa, 1, pg, 0, FF);
        cpu::tq_rows(cpu::TqIsa::scalar, 145, e.blob.data() + e.up_off, e.gu_row, H, pa, 1, pu, 0, FF);
        cpu::tq_rows(cpu::TqIsa::scalar, 146, e.blob.data() + e.down_off, e.d_row, FF, ph, 1, pd, 0, H);
        cpu::tq_gu_rows(cpu::TqIsa::scalar, 145, e.blob.data(), e.gu_row, e.up_off, H, pa, 1, pff, 0, FF);
        const uint64_t hg = hash(g.data(), FF), hu = hash(u.data(), FF), hd = hash(d.data(), FF), hf = hash(ff.data(), FF);
        if (print) {
            std::printf("hash gate=%.16llx up=%.16llx down=%.16llx swiglu=%.16llx\n",
                        (unsigned long long) hg, (unsigned long long) hu, (unsigned long long) hd, (unsigned long long) hf);
        } else {
            check(hg == kHashGate && hu == kHashUp && hd == kHashDown && hf == kHashSwiglu,
                  "the trellis rows' bits changed: gate=" + std::to_string((unsigned long long) hg) +
                  " up=" + std::to_string((unsigned long long) hu) + " down=" + std::to_string((unsigned long long) hd) +
                  " swiglu=" + std::to_string((unsigned long long) hf));
        }
    }

    std::printf("%s: %d failure(s)\n", fail ? "FAIL" : "ok", fail);
    return fail ? 1 : 0;
}
