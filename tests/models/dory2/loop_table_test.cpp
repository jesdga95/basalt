// tests/models/dory2/loop_table_test.cpp - the loop conditioning table against a double-precision recomputation, for every
// (loops, loop) of a small model with generated weights.
#include "models/dory2/loop_table.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>

using namespace basalt::models::dory2;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

/// A head's storage: BF16 bits, the values they hold, and the bias.
struct Store {
    std::vector<uint16_t> bits;
    std::vector<double> w;
    std::vector<float> b;
    Head head;
};

double value(uint16_t bits) {
    const uint32_t u = (uint32_t) bits << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

std::deque<Store> stores;
std::mt19937 rng(11);

const Store& make(int in, int out) {
    std::normal_distribution<float> d(0.f, 0.4f);
    Store& s = stores.emplace_back();
    for (int i = 0; i < in * out; ++i) {
        const float f = d(rng);
        uint32_t u;
        std::memcpy(&u, &f, sizeof u);
        s.bits.push_back((uint16_t) (u >> 16));
        s.w.push_back(value(s.bits.back()));
    }
    for (int o = 0; o < out; ++o) s.b.push_back(d(rng));
    s.head = {Matrix{s.bits.data(), kTypeBf16, 1.0f}, s.b.data(), in, out};
    return s;
}

std::vector<double> linear(const Store& s, const std::vector<double>& x) {
    std::vector<double> y;
    for (int o = 0; o < s.head.out; ++o) {
        double acc = s.b[(size_t) o];
        for (int i = 0; i < s.head.in; ++i) acc += s.w[(size_t) o * s.head.in + i] * x[(size_t) i];
        y.push_back(acc);
    }
    return y;
}

double worst = 0;
void compare(const float* got, std::vector<double> want, double add) {
    double top = 0, diff = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        want[i] += add;
        top = std::max(top, std::fabs(want[i]));
        diff = std::max(diff, std::fabs(want[i] - got[i]));
    }
    worst = std::max(worst, diff / top);
}

/// decode_row of a packed matrix, 3 rows of 256, against values decoded here from the block layouts.
void packed_rows(int type) {
    const int in = 256, values = type == kTypeNvfp4 ? 64 : 128, block = type == kTypeNvfp4 ? 36 : 132;
    const float scale = type == kTypeNvfp4 ? 0.375f : 1.0f;
    std::vector<uint8_t> w(packed_bytes(type, in, 3));
    check(w.size() == (size_t) (3 * in / values * block), "packed bytes");
    for (size_t i = 0; i < w.size(); ++i) {
        const int at = (int) (i % (size_t) block);
        const uint8_t r = (uint8_t) rng();
        w[i] = at < 4 ? (type == kTypeNvfp4 ? r % 127 : 110 + r % 30) : type == kTypeMxfp8 && (r & 127) == 127 ? 0 : r;
    }
    const auto e4m3 = [](int b) {
        const int e = b >> 3 & 15, m = b & 7;
        const double v = e ? std::ldexp(8 + m, e - 10) : std::ldexp(m, -9);
        return b & 128 ? -v : v;
    };
    static const double e2m1[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    std::vector<float> got((size_t) in);
    bool same = true;
    for (int row = 0; row < 3; ++row) {
        decode_row(Matrix{w.data(), type, scale}, in, row, got.data());
        for (int i = 0; i < in; ++i) {
            const uint8_t* b = w.data() + (row * in + i) / values * block;
            const int v = i % values, s = v / (values / 4), j = v % 16;
            double want;
            if (type == kTypeNvfp4) {
                const int n = b[4 + 8 * s + j % 8] >> (j < 8 ? 0 : 4) & 15;
                want = (n & 8 ? -1 : 1) * e2m1[n & 7] * e4m3(b[s]) * scale;
            } else {
                want = e4m3(b[4 + v]) * std::ldexp(1.0, b[s] - 127);
            }
            same = same && got[(size_t) i] == (float) want;
        }
    }
    check(same, type == kTypeNvfp4 ? "NVFP4 rows decode exactly" : "MXFP8 rows decode exactly");
}

}  // namespace

int main() {
    packed_rows(kTypeNvfp4);
    packed_rows(kTypeMxfp8);

    LoopShape s;
    s.dim = 12, s.cond = 8, s.rank = 4, s.n_cond = 3, s.max_loops = 3, s.default_loops = 4;   // past max_loops too
    const Store &m0 = make(16, 8), &m2 = make(8, 8);
    std::vector<const Store*> layer;
    LoopWeights w;
    w.mlp0 = m0.head, w.mlp2 = m2.head;
    for (int j = 0; j < s.n_cond; ++j) {
        for (int h = 0; h < 4; ++h) layer.push_back(&make(8, h == 3 ? s.rank : s.dim));
        w.layers.push_back({layer[4 * j]->head, layer[4 * j + 1]->head, layer[4 * j + 2]->head, layer[4 * j + 3]->head});
    }
    const Store &eg = make(8, 12), &eb = make(8, 12), &im = make(8, 12), &ex = make(8, 12);
    w.entry_gamma = eg.head, w.entry_beta = eb.head, w.input_mix = im.head, w.exit_gate = ex.head;

    std::vector<float> table(s.table_floats(s.default_loops));
    std::string err;
    check(build_loop_table(s, w, table.data(), err), err.c_str());
    int next = 0;
    for (int n = 1; n <= s.default_loops; ++n)
        for (int k = 0; k < n; ++k) {
            check(LoopShape::row(n, k) == next++, "rows are dense, in order of n then k");
            std::vector<double> x;
            for (const double v : {(k + 1.0) / n, std::min(n, 3) / 3.0})
                for (const bool sine : {false, true})
                    for (int i = 0; i < 4; ++i) {
                        const double a = v * std::pow(100.0, 1.0 - i / 4.0);
                        x.push_back(sine ? std::sin(a) : std::cos(a));
                    }
            std::vector<double> h = linear(m0, x);
            for (double& v : h) v = v / (1 + std::exp(-v));
            const std::vector<double> c = linear(m2, h);
            const float* r = table.data() + (size_t) LoopShape::row(n, k) * s.row_floats();
            for (int j = 0; j < s.n_cond; ++j) {
                compare(r + s.scale_off(j), linear(*layer[4 * j], c), 1);
                compare(r + s.shift_off(j), linear(*layer[4 * j + 1], c), 0);
                compare(r + s.gate_off(j), linear(*layer[4 * j + 2], c), 1);
                compare(r + s.agate_off(j), linear(*layer[4 * j + 3], c), 0);
            }
            compare(r + s.entry_scale_off(), linear(eg, c), 1);
            compare(r + s.entry_shift_off(), linear(eb, c), 0);
            compare(r + s.input_mix_off(), linear(im, c), 0);
            compare(r + s.exit_off(), linear(ex, c), k == 0 ? 1 : 0);
        }
    check((size_t) next == LoopShape::rows(s.default_loops), "row count");
    std::printf("loop table: %d rows, max relative error %.2e\n", next, worst);
    check(worst < 1e-5, "loop table against the double reference");

    LoopWeights bad = w;
    bad.layers[1].adapter_gate.out = s.dim;
    check(!build_loop_table(s, bad, table.data(), err) && !err.empty(), "a head that does not fit is refused");
    return failures ? 1 : 0;
}
