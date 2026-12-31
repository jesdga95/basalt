// tests/kernels/cpu/iq_planes_test.cpp - an i-quant expert computed from its bit planes (iq_planes.hpp) against the i-quant
// rows, bit for bit, and against a plain double-precision reference.
//
//     build/iq_planes_test
//
// DeepSeek's row geometry and its clamped SwiGLU, every pair of gate/up and down types its packs use, 1 to 8 tokens, random
// weights and weights with every code bit set or clear.  Checks: (1) the rows computed while the planes are written, and
// the rows computed from them, are the i-quant rows' bits, with the row range cut differently in the two passes; (2) a
// token's rows do not depend on how many tokens share the call or on its place among them; (3) rows outside the range are
// untouched; (4) the error against dequantized weights summed in double.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/iq_planes.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

constexpr int H = 5120, FF = 2304, MAXT = 8;
constexpr float kClamp = 10.f, kMark = 123.f;
using Rows = std::vector<std::vector<float>>;

void fill(uint8_t* p, size_t bytes, int type, uint64_t seed, int mode) {
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i < bytes; ++i) p[i] = mode == 1 ? 0xff : mode == 2 ? 0 : (uint8_t) rng();
    const size_t bs = ggml_type_size((ggml_type) type);
    for (size_t b = 0; b + bs <= bytes; b += bs) {
        const uint16_t d = (uint16_t) (0x1000 + (rng() & 0x7ff));   // a small positive fp16 scale
        std::memcpy(p + b, &d, 2);
    }
}

// block_q8_K: float d, int8 qs[256], int16 bsums[16]
std::vector<double> dequant_q8_K(const uint8_t* p, int n) {
    std::vector<double> y((size_t) n);
    for (int i = 0; i < n; ++i) {
        const uint8_t* b = p + (size_t) (i / 256) * 292;
        float d;
        std::memcpy(&d, b, 4);
        y[(size_t) i] = (double) d * (double) (int8_t) b[4 + i % 256];
    }
    return y;
}

double dot(int type, const uint8_t* row, const std::vector<double>& a) {
    std::vector<float> w(a.size());
    ggml_get_type_traits((ggml_type) type)->to_float(row, w.data(), (int64_t) a.size());
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += (double) w[i] * a[i];
    return s;
}

struct Error {
    double abs = 0, rel = 0;
    void add(double got, double want) {
        abs = std::max(abs, std::fabs(got - want));
        rel = std::max(rel, std::fabs(got - want) / std::max(1e-3, std::fabs(want)));
    }
};

size_t differing(const Rows& a, const Rows& b, int nt, int rows) {
    size_t n = 0;
    for (int t = 0; t < nt; ++t)
        for (int r = 0; r < rows; ++r) n += std::memcmp(&a[(size_t) t][(size_t) r], &b[(size_t) t][(size_t) r], 4) != 0;
    return n;
}

}  // namespace

int main() {
    int bad = 0;
    for (const auto& [gu, down] : {std::pair{19, 19}, {19, 16}, {16, 22}, {16, 17}, {17, 17}}) {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(gu, down, H, FF, f, err, kClamp)) {
            std::printf("native_fmt(%d, %d): %s\n", gu, down, err.c_str());
            return 1;
        }
        if (!cpu::iq_planes_fits(f)) {
            std::printf("iq_planes_test SKIPPED: this CPU does not compute i-quant experts from bit planes\n");
            return 77;
        }
        size_t diff = 0, order = 0, outside = 0;
        Error gate_up, down_rows;
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<uint8_t> blob(f.bytes), planes(cpu::iq_planes_layout(f).bytes);
            fill(blob.data(), f.down_off, gu, 40 + (uint64_t) (gu * 3 + mode), mode);
            fill(blob.data() + f.down_off, f.bytes - f.down_off, down, 90 + (uint64_t) (down * 3 + mode), mode);
            std::mt19937 rng(7 + (unsigned) mode);
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<std::vector<uint8_t>> act(MAXT, std::vector<uint8_t>(f.act_bytes)), hq(MAXT, std::vector<uint8_t>(f.h_bytes));
            const void *ap[MAXT], *hp[MAXT];
            for (int t = 0; t < MAXT; ++t) {
                std::vector<float> x(H), h(FF);
                for (float& v : x) v = nd(rng);
                for (float& v : h) v = nd(rng);
                cpu::native_quant_act(f, x.data(), act[(size_t) t].data());
                cpu::native_quant_h(f, h.data(), hq[(size_t) t].data());
                ap[t] = act[(size_t) t].data();
                hp[t] = hq[(size_t) t].data();
            }
            // rows [0, n) of the first `nt` of `in` in parts of `step`; `kind` 0 the blob, 1 the planes while written, 2 the planes
            const auto run = [&](bool is_down, int kind, const void* const* in, int nt, int step) {
                const int n = is_down ? H : FF;
                Rows out((size_t) nt, std::vector<float>((size_t) n + 1, kMark));
                float* o[MAXT];
                for (int t = 0; t < nt; ++t) o[t] = out[(size_t) t].data();
                for (int r = 0; r < n; r += step) {
                    const int e = std::min(n, r + step);
                    if (kind == 0 && is_down) cpu::native_down_rows(f, blob.data(), in, nt, o, r, e);
                    else if (kind == 0) cpu::native_gu_rows(f, blob.data(), in, nt, o, r, e);
                    else if (is_down) cpu::iq_planes_down_rows(f, blob.data(), planes.data(), kind == 1, in, nt, o, r, e);
                    else cpu::iq_planes_gu_rows(f, blob.data(), planes.data(), kind == 1, in, nt, o, r, e);
                }
                for (int t = 0; t < nt; ++t) outside += out[(size_t) t][(size_t) n] != kMark;
                return out;
            };
            for (const bool is_down : {false, true}) {
                const void* const* in = is_down ? hp : ap;
                const int n = is_down ? H : FF;
                Rows all;
                for (int nt = 1; nt <= MAXT; ++nt) {
                    std::fill(planes.begin(), planes.end(), (uint8_t) 0xa5);
                    all = run(is_down, 0, in, nt, 64);
                    diff += differing(all, run(is_down, 1, in, nt, 48), nt, n);
                    diff += differing(all, run(is_down, 2, in, nt, 96), nt, n);
                }
                for (int t = 0; t < MAXT; ++t) order += differing({all[(size_t) t]}, run(is_down, 2, in + t, 1, 96), 1, n);
                for (const int t : {0, MAXT - 1}) {
                    const std::vector<double> a = dequant_q8_K((const uint8_t*) in[t], n == H ? FF : H);
                    for (int r = 0; r < n; r += 97) {
                        if (is_down) {
                            down_rows.add(all[(size_t) t][(size_t) r], dot(down, blob.data() + f.down_off + (size_t) r * f.d_row, a));
                            continue;
                        }
                        const double g = std::min((double) kClamp, dot(gu, blob.data() + (size_t) r * f.gu_row, a));
                        const double u = std::clamp(dot(gu, blob.data() + f.up_off + (size_t) r * f.gu_row, a), -(double) kClamp, (double) kClamp);
                        gate_up.add(all[(size_t) t][(size_t) r], g / (1.0 + std::exp(-g)) * u);
                    }
                }
            }
        }
        std::printf("  types %d/%d: %zu words differ from the i-quant rows, %zu across token counts, %zu written outside; against double: "
                    "gate/up max abs %.3g rel %.3g, down max abs %.3g rel %.3g\n",
                    gu, down, diff, order, outside, gate_up.abs, gate_up.rel, down_rows.abs, down_rows.rel);
        bad += diff != 0 || order != 0 || outside != 0 || gate_up.rel > 1e-3 || down_rows.rel > 1e-3;
    }
    std::printf("iq_planes_test: %s\n", bad ? "FAIL" : "ok");
    return bad != 0;
}
