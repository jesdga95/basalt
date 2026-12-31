// tests/core/redraw_counter_test.cpp - CPU check that masked and biased redraws use disjoint Philox counters.
#include "basalt/core/head_draws.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

uint32_t mulhi(uint32_t a, uint32_t b) {
    return (uint32_t) (((uint64_t) a * (uint64_t) b) >> 32);
}

// Mirrors basalt::kernels::philox_uniform in src/kernels/cuda/philox.cuh.
float host_philox_uniform(uint64_t seed, uint64_t counter, uint32_t purpose = 0) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int i = 0; i < 10; ++i) {
        const uint32_t hi0 = mulhi(0x9E3779B9u, c0);
        const uint32_t hi1 = mulhi(0xBB67AE85u, c2);
        const uint32_t lo0 = 0x9E3779B9u * c0;
        const uint32_t lo1 = 0xBB67AE85u * c2;
        const uint32_t n0 = hi1 ^ c1 ^ (uint32_t) i;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ c3 ^ purpose;
        const uint32_t n3 = lo0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

int pick_from_probs(float u, const double probs[3], bool ban_zero) {
    const double sum = ban_zero ? (probs[1] + probs[2]) : (probs[0] + probs[1] + probs[2]);
    const double thr = (double) u * sum;
    double acc = 0.0;
    for (int v = ban_zero ? 1 : 0; v < 3; ++v) {
        acc += probs[v];
        if (thr < acc) return v;
    }
    return 2;
}

int pick_greedy(const double probs[3], bool ban_zero) {
    int best = -1;
    double best_p = -1.0;
    for (int v = ban_zero ? 1 : 0; v < 3; ++v) {
        if (probs[v] > best_p) {
            best_p = probs[v];
            best = v;
        }
    }
    return best;
}

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

}  // namespace

int main() {
    using basalt::core::kRedrawBiasBit;
    using basalt::core::kRedrawMaskBit;
    using basalt::core::redraw_counter;

    const double probs[3] = {0.40, 0.35, 0.25};
    const double target = 0.35 / 0.60;
    const uint64_t seed = 123456789ull;
    const int trials = 20000;

    // Bit assignment and independence for typical decode positions.
    const uint64_t base = 42ull;
    check(redraw_counter(base, false, false) == base, "unmasked/unbiased keeps counter");
    check(redraw_counter(base, true, false) == (base ^ kRedrawMaskBit), "mask flips bit 63");
    check(redraw_counter(base, false, true) == (base ^ kRedrawBiasBit), "bias-only flips bit 62");
    check(redraw_counter(base, true, true) == (base ^ kRedrawMaskBit), "mask+bias uses bit 63");
    check(redraw_counter(base, true, false) != redraw_counter(base, false, true), "mask and bias counters differ");
    check(redraw_counter(base, true, false) != base && redraw_counter(base, false, true) != base,
          "redraw counters differ from original pick counter");

    int refused = 0, mask_y1 = 0, mask_y2 = 0, bias_y1 = 0, bias_y2 = 0;
    int mask_all_y1 = 0, mask_all_y2 = 0, bias_all_y1 = 0, bias_all_y2 = 0;
    for (int i = 0; i < trials; ++i) {
        const uint64_t ctr = (uint64_t) i + 1000ull;
        const int first = pick_from_probs(host_philox_uniform(seed, ctr), probs, false);
        if (first != 0) {
            if (first == 1) { ++mask_all_y1; ++bias_all_y1; }
            else if (first == 2) { ++mask_all_y2; ++bias_all_y2; }
            continue;
        }
        ++refused;
        const int ym = pick_from_probs(host_philox_uniform(seed, redraw_counter(ctr, true, false)), probs, true);
        const int yb = pick_from_probs(host_philox_uniform(seed, redraw_counter(ctr, false, true)), probs, true);
        if (ym == 1) { ++mask_y1; ++mask_all_y1; }
        else if (ym == 2) { ++mask_y2; ++mask_all_y2; }
        if (yb == 1) { ++bias_y1; ++bias_all_y1; }
        else if (yb == 2) { ++bias_y2; ++bias_all_y2; }
    }

    const double p_mask_1 = refused > 0 ? (double) mask_y1 / (double) refused : -1.0;
    const double p_mask_2 = refused > 0 ? (double) mask_y2 / (double) refused : -1.0;
    const double p_bias_1 = refused > 0 ? (double) bias_y1 / (double) refused : -1.0;
    const double p_bias_2 = refused > 0 ? (double) bias_y2 / (double) refused : -1.0;
    const double p_mask_all_1 = (double) mask_all_y1 / (double) trials;
    const double p_mask_all_2 = (double) mask_all_y2 / (double) trials;
    const double p_bias_all_1 = (double) bias_all_y1 / (double) trials;
    const double p_bias_all_2 = (double) bias_all_y2 / (double) trials;

    std::printf("redraw_counter_test (trials=%d, refused=%d, target P(y=1)=%.4f, P(y=2)=%.4f):\n",
                trials, refused, target, 1.0 - target);
    std::printf("  mask redraw:  P(y=1)=%.4f P(y=2)=%.4f (err=%+.4f)\n", p_mask_1, p_mask_2, p_mask_1 - target);
    std::printf("  mask overall: P(y=1)=%.4f P(y=2)=%.4f (err=%+.4f)\n", p_mask_all_1, p_mask_all_2, p_mask_all_1 - target);
    std::printf("  bias redraw:  P(y=1)=%.4f P(y=2)=%.4f (err=%+.4f)\n", p_bias_1, p_bias_2, p_bias_1 - target);
    std::printf("  bias overall: P(y=1)=%.4f P(y=2)=%.4f (err=%+.4f)\n", p_bias_all_1, p_bias_all_2, p_bias_all_1 - target);

    check(refused > 7000 && refused < 9000, "expected ~40% refused picks");
    check(std::fabs(p_mask_1 - target) < 0.015, "mask redraw P(y=1) matches 0.35/0.60");
    check(std::fabs(p_mask_2 - (1.0 - target)) < 0.015, "mask redraw P(y=2) matches 0.25/0.60");
    check(std::fabs(p_mask_all_1 - target) < 0.010, "mask overall P(y=1) matches 0.35/0.60");
    check(std::fabs(p_mask_all_2 - (1.0 - target)) < 0.010, "mask overall P(y=2) matches 0.25/0.60");
    check(std::fabs(p_bias_1 - target) < 0.015, "bias redraw P(y=1) matches 0.35/0.60");
    check(std::fabs(p_bias_2 - (1.0 - target)) < 0.015, "bias redraw P(y=2) matches 0.25/0.60");
    check(std::fabs(p_bias_all_1 - target) < 0.010, "bias overall P(y=1) matches 0.35/0.60");
    check(std::fabs(p_bias_all_2 - (1.0 - target)) < 0.010, "bias overall P(y=2) matches 0.25/0.60");

    // Greedy argmax does not consult the counter.
    check(pick_greedy(probs, true) == 1, "greedy redraw picks token 1");

    if (g_fail != 0) return 1;
    std::printf("redraw_counter_test: ok\n");
    return 0;
}
