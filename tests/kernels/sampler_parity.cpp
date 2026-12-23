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

namespace {

int row_seeds_parity() {
    constexpr int V = 202048;
    const int row_counts[] = {32, 64};
    const int top_ks[] = {1, 16, 32, 40, 64, 128, 0};
    constexpr int RMAX = 64;
    std::mt19937_64 rng(987654321);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> h((size_t) RMAX * V);
    std::vector<uint64_t> seeds(RMAX), ctrs(RMAX);
    float* d_l = nullptr;
    int *d_ref = nullptr, *d_out = nullptr;
    uint64_t *d_seed = nullptr, *d_ctr = nullptr;
    check(cudaMalloc(&d_l, (size_t) RMAX * V * sizeof(float)), "row_seeds logits");
    check(cudaMalloc(&d_ref, RMAX * sizeof(int)), "row_seeds ref");
    check(cudaMalloc(&d_out, RMAX * sizeof(int)), "row_seeds out");
    check(cudaMalloc(&d_seed, RMAX * sizeof(uint64_t)), "row_seeds seeds");
    check(cudaMalloc(&d_ctr, RMAX * sizeof(uint64_t)), "row_seeds ctrs");
    for (float& v : h) v = nd(rng);
    for (int t = 0; t < RMAX; ++t) {
        seeds[t] = rng();
        ctrs[t] = rng() % 100000;
    }
    check(cudaMemcpy(d_l, h.data(), (size_t) RMAX * V * sizeof(float), cudaMemcpyHostToDevice), "row_seeds upload logits");
    check(cudaMemcpy(d_seed, seeds.data(), RMAX * sizeof(uint64_t), cudaMemcpyHostToDevice), "row_seeds upload seeds");
    check(cudaMemcpy(d_ctr, ctrs.data(), RMAX * sizeof(uint64_t), cudaMemcpyHostToDevice), "row_seeds upload ctrs");
    int bad = 0;
    for (int R : row_counts) {
        for (int k : top_ks) {
            basalt::kernels::SamplerParams p;
            p.top_k = k;
            p.top_p = 0.9f;
            p.min_p = 0.05f;
            p.temperature = 0.8f;
            for (int t = 0; t < R; ++t) {
                basalt::kernels::SamplerParams one = p;
                one.seed = seeds[t];
                one.counter = ctrs[t];
                basalt::kernels::sample_tokens(d_l + (size_t) t * V, 1, V, nullptr, 0, one, d_ref + t, nullptr);
            }
            basalt::kernels::SamplerParams all = p;
            all.row_seeds = d_seed;
            all.row_counters = d_ctr;
            basalt::kernels::sample_tokens(d_l, R, V, nullptr, 0, all, d_out, nullptr);
            std::vector<int> a(R), b(R);
            check(cudaMemcpy(a.data(), d_ref, R * sizeof(int), cudaMemcpyDeviceToHost), "row_seeds copy ref");
            check(cudaMemcpy(b.data(), d_out, R * sizeof(int), cudaMemcpyDeviceToHost), "row_seeds copy out");
            int diff = 0;
            for (int t = 0; t < R; ++t) diff += a[t] != b[t];
            std::printf("  row_seeds rows=%2d top_k=%3d: %s (%d of %d differ)\n", R, k, diff ? "*** WRONG ***" : "matches", diff, R);
            bad += diff;
        }
    }
    cudaFree(d_l);
    cudaFree(d_ref);
    cudaFree(d_out);
    cudaFree(d_seed);
    cudaFree(d_ctr);
    return bad;
}

}  // namespace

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
        return 0;
    }
    int bad = 0;
    selftest_a(bad);
    selftest_b(bad);

    bad += probe_parity();
    bad += split_parity(false);
    bad += row_seeds_parity();

    std::printf("\nsampler: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("sampler_parity OK\n");
    return 0;
}
