// src/models/mistral5/kernels/scan_parity.hpp - bitwise prompt state and readout over repeated ring turns.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"

namespace basalt::models::mistral5::kernel_test {

inline bool test_scan_bits() {
    constexpr int R = 129;
    Rng rng(87);
    const auto data = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (float& x : v) x = (rng.unit() - 0.5f) * scale;
        return dev(v);
    };
    const uint64_t outputs[] = {0x921ecac5861ad011ull, 0x428d7b34e39a056cull, 0xa977fb72d9c8b655ull, 0x06ce4ed0568c1fe6ull};
    const uint64_t states[] = {0xd6cb66eb876d07f5ull, 0x0363adaf6a93edd0ull, 0xbbf3f2d2b58798caull, 0x498f8d4f71a0edbdull};
    bool ok = true;
    for (int n = 1; n <= 4; ++n) {
        GdpShape g;
        g.n = n;
        const int lab = g.heads * (1 + n + g.rec_n()), cols = g.out_cols();
        const size_t count = (size_t) cols * kGdpK;
        float* conv = data((size_t) R * g.conv_cols(), 0.125f);
        float* ab = data((size_t) R * lab, 1.f);
        float* state = data(count, 0.0625f);
        float* split = zeros<float>(count);
        cudaMemcpy(split, state, count * sizeof(float), cudaMemcpyDeviceToDevice);
        float* out = zeros<float>((size_t) R * cols);
        gdp_gram(conv, g.conv_cols(), ab, lab, R, g, nullptr);
        gdp_scan_prompt(conv, g.conv_cols(), ab, lab, state, state, R, g, out, nullptr);
        const auto y = host(out, (size_t) R * cols), s = host(state, count);
        const auto hy = fnv1a64(y.data(), y.size() * sizeof(float)), hs = fnv1a64(s.data(), s.size() * sizeof(float));
#if BASALT_CUDA_CC >= 90
        ok &= hy == outputs[n - 1] && hs == states[n - 1];
#else
        (void) outputs;
        (void) states;
        (void) hy;
        (void) hs;
#endif
        // Exercise both sides of the first ring wrap, including a separate destination for the state.
        for (int cut : {7, 8, 9, 63}) {
            cudaMemset(out, 0xff, y.size() * sizeof(float));
            gdp_scan_prompt(conv, g.conv_cols(), ab, lab, split, state, cut, g, out, nullptr);
            gdp_scan_prompt(conv + cut * g.conv_cols(), g.conv_cols(), ab + cut * lab, lab, state, state, R - cut, g,
                            out + cut * cols, nullptr);
            ok &= host(out, y.size()) == y && host(state, count) == s;
        }
        cudaFree(split);
        cudaFree(conv), cudaFree(ab), cudaFree(state), cudaFree(out);
    }
    return ok;
}

}  // namespace basalt::models::mistral5::kernel_test
