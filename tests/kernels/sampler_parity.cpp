// tests/kernels/sampler_parity.cpp - the test for the sampler chain.
//
// THE CHECK THAT MATTERS IS THAT THE ORDER IS OBSERVABLE.  A sampler in the wrong order still returns a valid token, so
// "it produced a token" proves nothing; and because temperature is MONOTONIC it does not change which tokens `top_k`
// keeps, so a top-k-only fixture cannot see the order either.  What it changes is `top_p`'s CUT: at T < 1 the
// distribution sharpens, the cumulative mass reaches p sooner, and fewer tokens survive.
//
// So this builds a fixture where that happens, computes the greedy pick under BOTH orders, and requires them to
// DIFFER - then requires the kernel to agree with the specified one.  Without the first half, the test would pass
// against either order.
#include "sampler_parity.hpp"

using namespace sampler_parity_test;

int main(int argc, char** argv) {
    bool selftest = false, bench = false, split = false, drawn = false, dist = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--dist") dist = true;
        else if (std::string(argv[i]) == "--selftest") selftest = true;
        else if (std::string(argv[i]) == "--bench") bench = true;
        else if (std::string(argv[i]) == "--split") split = true;
        else if (std::string(argv[i]) == "--drawn") drawn = true;
        else { std::fprintf(stderr, "usage: sampler_parity [--selftest] [--bench] [--split [--bench]] [--drawn] [--dist]\n"); return 2; }
    }
    if (dist) return dist_loop();
    if (drawn) {
        const int bad = drawn_parity();
        std::printf(bad ? "DRAWN PARITY FAIL (%d)\n" : "DRAWN PARITY OK\n", bad);
        return bad ? 1 : 0;
    }
    if (split) {
        const int bad = split_parity(bench);
        std::printf(bad ? "SPLIT PARITY FAIL (%d)\n" : "SPLIT PARITY OK\n", bad);
        return bad ? 1 : 0;
    }
    if (bench) {
        bench_sampled();
        bench_relax_probe();
        return 0;
    }
    int bad = 0;
    selftest_a(bad);
    selftest_b(bad);

    bad += probe_parity();
    bad += relax_probe_parity();
    bad += split_parity(false);

    std::printf("\nsampler: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("sampler_parity OK\n");
    return 0;
}
