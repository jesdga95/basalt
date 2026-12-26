// src/models/dory2/loop_table.cpp - the loop conditioning table (see loop_table.hpp). Float math, row by row.
#include "models/dory2/loop_table.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::dory2 {
namespace {

/// y = W x + b, W out x in in its type, decoded row by row.
void lin(const Head& h, const float* x, float* y) {
    std::vector<float> row((size_t) h.in);
    for (int o = 0; o < h.out; ++o) {
        decode_row(h.w, h.in, o, row.data());
        float acc = h.b[o];
        for (int i = 0; i < h.in; ++i) acc += row[(size_t) i] * x[i];
        y[o] = acc;
    }
}

/// emb(v) = concat(cos a, sin a), a_i = v f_i 100, f_i = exp(-ln 100 i / half); `out` has 2 half floats.
void emb(float v, int half, float* out) {
    const float ln100 = std::log(100.f);
    for (int i = 0; i < half; ++i) {
        const float f = std::exp(-ln100 * (float) i / (float) half);
        const float a = v * f * 100.f;
        out[i] = std::cos(a);
        out[half + i] = std::sin(a);
    }
}

bool fits(const Head& h, int in, int out) {
    return h.w && h.b != nullptr && h.in == in && h.out == out;
}

}  // namespace

std::string check_loop_weights(const LoopShape& s, const LoopWeights& w) {
    if (s.dim <= 0 || s.cond <= 0 || s.cond % 2 != 0 || s.rank <= 0) return "loop shape is empty";
    if (!fits(w.mlp0, 2 * s.cond, s.cond)) return "loop_conditioner.mlp.0 does not fit";
    if (!fits(w.mlp2, s.cond, s.cond)) return "loop_conditioner.mlp.2 does not fit";
    if ((int) w.layers.size() != s.n_cond) return "conditioned layer count does not fit";
    for (const CondHeads& c : w.layers) {
        if (!fits(c.gamma, s.cond, s.dim) || !fits(c.beta, s.cond, s.dim) || !fits(c.gate, s.cond, s.dim) ||
            !fits(c.adapter_gate, s.cond, s.rank))
            return "a conditioned layer's head does not fit";
    }
    for (const Head* h : {&w.entry_gamma, &w.entry_beta, &w.input_mix, &w.exit_gate})
        if (!fits(*h, s.cond, s.dim)) return "a loop seam head does not fit";
    return {};
}

void loop_conditioning(const LoopShape& s, const LoopWeights& w, int n, int k, float* c) {
    const int half = s.cond / 2;
    const int mx = s.max_loops;
    std::vector<float> x((size_t) 2 * s.cond), h((size_t) s.cond);
    emb((float) (k + 1) / (float) n, half, x.data());
    emb((float) std::min(n, mx) / (float) mx, half, x.data() + s.cond);
    lin(w.mlp0, x.data(), h.data());
    for (float& v : h) v = v / (1.f + std::exp(-v));   // silu
    lin(w.mlp2, h.data(), c);
}

bool build_loop_table(const LoopShape& s, const LoopWeights& w, float* out, std::string& err) {
    err = check_loop_weights(s, w);
    if (!err.empty()) return false;
    const size_t rf = s.row_floats();
    std::vector<float> c((size_t) s.cond);
    for (int n = 1; n <= s.default_loops; ++n) {
        for (int k = 0; k < n; ++k) {
            float* r = out + (size_t) LoopShape::row(n, k) * rf;
            loop_conditioning(s, w, n, k, c.data());
            for (int j = 0; j < s.n_cond; ++j) {
                const CondHeads& ch = w.layers[(size_t) j];
                lin(ch.gamma, c.data(), r + s.scale_off(j));
                for (int i = 0; i < s.dim; ++i) r[s.scale_off(j) + i] += 1.f;
                lin(ch.beta, c.data(), r + s.shift_off(j));
                lin(ch.gate, c.data(), r + s.gate_off(j));
                for (int i = 0; i < s.dim; ++i) r[s.gate_off(j) + i] += 1.f;
                lin(ch.adapter_gate, c.data(), r + s.agate_off(j));
            }
            lin(w.entry_gamma, c.data(), r + s.entry_scale_off());
            for (int i = 0; i < s.dim; ++i) r[s.entry_scale_off() + i] += 1.f;
            lin(w.entry_beta, c.data(), r + s.entry_shift_off());
            lin(w.input_mix, c.data(), r + s.input_mix_off());
            lin(w.exit_gate, c.data(), r + s.exit_off());
            for (int i = 0; i < s.dim; ++i) r[s.exit_off() + i] += k == 0 ? 1.f : 0.f;
        }
    }
    return true;
}

}  // namespace basalt::models::dory2
