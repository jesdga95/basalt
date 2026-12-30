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

#include <random>

using namespace sampler_parity_test;

// Fused vs unfused greedy top-prob: sample_greedy_top_prob against sample_tokens + row_top_prob + map_ids, the
// decomposition it is documented to be bitwise. Random rows plus tie rows (a full tie, and a tied second half: the
// lowest index wins both), a sparse subset map and no map, the mapped draft geometry (33280 entries) among them.
// Ids must match the CPU argmax exactly, probabilities must match the CPU double reference within tolerance and
// each other bit for bit, and a row's outputs must not depend on the batch width it ran at or its position in it
// (the first rows are rerun alone and in smaller batches). The unfused check runs even where the fused launch
// cannot; only the fused-vs-unfused comparison is skipped there.
int top_prob_parity() {
    namespace k = basalt::kernels;
    struct Geom {
        int rows, nv;
        bool mapped;
    };
    const Geom geoms[] = {{3, 131072, true}, {5, 33280, true}, {17, 5000, true}, {64, 257, false}};
    cudaStream_t s = nullptr;
    check(cudaStreamCreate(&s), "stream");
    k::SamplerParams gp;
    gp.greedy = true;
    int bad = 0;
    bool any_fused = false;
    for (const Geom& g : geoms) {
        const size_t n = (size_t) g.rows * (size_t) g.nv;
        std::vector<float> lg(n);
        std::mt19937 rng(1234 + (unsigned) g.nv);
        std::normal_distribution<float> nd(0.0f, 4.0f);
        for (float& v : lg) v = nd(rng);
        // tie rows: row 0 all equal (pick 0), row 1 a tied second half (pick nv/2)
        for (int i = 0; i < g.nv; ++i) lg[(size_t) i] = 1.0f;
        for (int i = g.nv / 2; i < g.nv; ++i) lg[(size_t) g.nv + (size_t) i] = 3.0f;
        for (int i = 0; i < g.nv / 2; ++i) lg[(size_t) g.nv + (size_t) i] = -5.0f;
        std::vector<int32_t> mp((size_t) g.nv);
        for (int i = 0; i < g.nv; ++i) mp[(size_t) i] = i * 3 + 7;  // sparse subset map with holes
        float* dl = nullptr;
        int32_t* dm = nullptr;
        int* of = nullptr;
        int* ou = nullptr;
        float* pf = nullptr;
        float* pu = nullptr;
        check(cudaMalloc(&dl, n * sizeof(float)), "malloc");
        check(cudaMalloc(&of, (size_t) g.rows * sizeof(int)), "malloc");
        check(cudaMalloc(&ou, (size_t) g.rows * sizeof(int)), "malloc");
        check(cudaMalloc(&pf, (size_t) g.rows * sizeof(float)), "malloc");
        check(cudaMalloc(&pu, (size_t) g.rows * sizeof(float)), "malloc");
        check(cudaMemcpy(dl, lg.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy");
        if (g.mapped) {
            check(cudaMalloc(&dm, (size_t) g.nv * sizeof(int32_t)), "malloc");
            check(cudaMemcpy(dm, mp.data(), (size_t) g.nv * sizeof(int32_t), cudaMemcpyHostToDevice), "copy");
        }
        const int32_t* dmap = g.mapped ? dm : nullptr;
        // Sentinels in every output slot before each launch sequence: a missed write stays -1 / NaN and fails
        // below instead of passing on a previous run's values in the same buffer.
        const auto sentinel = [&](int* o, float* p, int rows) {
            check(cudaMemset(o, 0xFF, (size_t) rows * sizeof(int)), "sentinel");
            const uint32_t nan_bits = 0x7fc00000u;
            std::vector<float> fill((size_t) rows);
            for (float& v : fill) std::memcpy(&v, &nan_bits, sizeof(v));
            check(cudaMemcpy(p, fill.data(), (size_t) rows * sizeof(float), cudaMemcpyHostToDevice), "sentinel");
        };
        sentinel(of, pf, g.rows);
        sentinel(ou, pu, g.rows);
        const bool fused = k::sample_greedy_top_prob(dl, g.rows, g.nv, dmap, of, pf, s);
        if (fused) any_fused = true;
        k::sample_tokens(dl, g.rows, g.nv, nullptr, 0, gp, ou, s);
        k::row_top_prob(dl, g.rows, g.nv, ou, pu, s);
        if (g.mapped) k::map_ids(ou, dm, g.rows, s);
        check(cudaStreamSynchronize(s), "sync");
        std::vector<int> hf((size_t) g.rows), hu((size_t) g.rows);
        std::vector<float> vf((size_t) g.rows), vu((size_t) g.rows);
        check(cudaMemcpy(hu.data(), ou, (size_t) g.rows * sizeof(int), cudaMemcpyDeviceToHost), "back");
        check(cudaMemcpy(vu.data(), pu, (size_t) g.rows * sizeof(float), cudaMemcpyDeviceToHost), "back");
        if (fused) {
            check(cudaMemcpy(hf.data(), of, (size_t) g.rows * sizeof(int), cudaMemcpyDeviceToHost), "back");
            check(cudaMemcpy(vf.data(), pf, (size_t) g.rows * sizeof(float), cudaMemcpyDeviceToHost), "back");
        }
        int bad_ids = 0, bad_bits = 0, bad_cpu = 0, bad_width = 0;
        double max_abs = 0.0, max_rel = 0.0;
        for (int t = 0; t < g.rows; ++t) {
            const float* row = lg.data() + (size_t) t * (size_t) g.nv;
            int arg = 0;
            for (int i = 1; i < g.nv; ++i) if (row[i] > row[arg]) arg = i;  // lowest index wins a tie
            double sum = 0.0;
            for (int i = 0; i < g.nv; ++i) sum += std::exp((double) row[i] - (double) row[arg]);
            const double ref = 1.0 / sum;
            const int want = g.mapped ? mp[(size_t) arg] : arg;
            if (hu[(size_t) t] != want || (fused && hf[(size_t) t] != want)) ++bad_ids;
            for (const float* v : {&vu[(size_t) t], fused ? &vf[(size_t) t] : nullptr}) {
                if (v == nullptr) continue;
                const double d = std::fabs((double) *v - ref);
                max_abs = std::max(max_abs, d);
                if (ref > 0.0) max_rel = std::max(max_rel, d / ref);
                if (!std::isfinite(*v) || d > 1e-5 || (ref > 0.0 && d / ref > 1e-4)) ++bad_cpu;
            }
            if (fused && std::memcmp(&vf[(size_t) t], &vu[(size_t) t], sizeof(float)) != 0) ++bad_bits;
        }
        // Width and position invariance: subsets of the same rows again at widths 1..3 and at shifted positions
        // (offsets into the same buffer), outputs sentinel-filled first so a missed write cannot pass on stale
        // values, and a fused refusal at a narrow width after succeeding at full width is a failure.
        const int spans[][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}};
        for (const auto& sp : spans) {
            const int off = sp[0], w = sp[1];
            if (off + w > g.rows) continue;
            const float* sub = dl + (size_t) off * (size_t) g.nv;
            sentinel(of, pf, w);
            sentinel(ou, pu, w);
            k::sample_tokens(sub, w, g.nv, nullptr, 0, gp, ou, s);
            k::row_top_prob(sub, w, g.nv, ou, pu, s);
            if (g.mapped) k::map_ids(ou, dm, w, s);
            bool fused_w = true;
            if (fused) fused_w = k::sample_greedy_top_prob(sub, w, g.nv, dmap, of, pf, s);
            check(cudaStreamSynchronize(s), "sync");
            if (fused && !fused_w) ++bad_width;
            std::vector<int> hw((size_t) w);
            std::vector<float> pw((size_t) w);
            check(cudaMemcpy(hw.data(), ou, (size_t) w * sizeof(int), cudaMemcpyDeviceToHost), "back");
            check(cudaMemcpy(pw.data(), pu, (size_t) w * sizeof(float), cudaMemcpyDeviceToHost), "back");
            for (int t = 0; t < w; ++t)
                if (hw[(size_t) t] != hu[(size_t) (off + t)] ||
                    std::memcmp(&pw[(size_t) t], &vu[(size_t) (off + t)], sizeof(float)) != 0)
                    ++bad_width;
            if (fused && fused_w) {
                check(cudaMemcpy(hw.data(), of, (size_t) w * sizeof(int), cudaMemcpyDeviceToHost), "back");
                check(cudaMemcpy(pw.data(), pf, (size_t) w * sizeof(float), cudaMemcpyDeviceToHost), "back");
                for (int t = 0; t < w; ++t)
                    if (hw[(size_t) t] != hf[(size_t) (off + t)] ||
                        std::memcmp(&pw[(size_t) t], &vf[(size_t) (off + t)], sizeof(float)) != 0)
                        ++bad_width;
            }
        }
        bad += bad_ids + bad_bits + bad_cpu + bad_width;
        std::printf("  top_prob %d rows of %d (%s): fused %s, bad ids %d, bits %d, cpu %d, width %d, vs cpu max abs %.3g rel %.3g\n",
                    g.rows, g.nv, g.mapped ? "mapped" : "unmapped", fused ? "ran" : "skipped", bad_ids, bad_bits,
                    bad_cpu, bad_width, max_abs, max_rel);
        if (fused && g.nv == 33280) {
            // the moved kernels' profile at the draft geometry: one fused launch against the trio's three,
            // bytes moved counted per launch shape (the trio reads the logits twice)
            const int iters = 200;
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            check(cudaEventCreate(&e0), "event");
            check(cudaEventCreate(&e1), "event");
            const double bytes = (double) g.rows * (double) g.nv * 4.0;
            check(cudaEventRecord(e0, s), "event");
            for (int i = 0; i < iters; ++i) (void) k::sample_greedy_top_prob(dl, g.rows, g.nv, dmap, of, pf, s);
            check(cudaEventRecord(e1, s), "event");
            check(cudaEventSynchronize(e1), "event");
            float ms = 0.0f;
            check(cudaEventElapsedTime(&ms, e0, e1), "event");
            const double fus = ms * 1000.0 / iters;
            check(cudaEventRecord(e0, s), "event");
            for (int i = 0; i < iters; ++i) {
                k::sample_tokens(dl, g.rows, g.nv, nullptr, 0, gp, ou, s);
                k::row_top_prob(dl, g.rows, g.nv, ou, pu, s);
                if (g.mapped) k::map_ids(ou, dm, g.rows, s);
            }
            check(cudaEventRecord(e1, s), "event");
            check(cudaEventSynchronize(e1), "event");
            check(cudaEventElapsedTime(&ms, e0, e1), "event");
            const double unf = ms * 1000.0 / iters;
            std::printf("  top_prob bench %d rows of %d: fused %.2f us/call (%.1f GB/s), unfused %.2f us/call (%.1f GB/s)\n",
                        g.rows, g.nv, fus, bytes / fus / 1000.0, unf, 2.0 * bytes / unf / 1000.0);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
        cudaFree(dl), cudaFree(of), cudaFree(ou), cudaFree(pf), cudaFree(pu), cudaFree(dm);
    }
    int device = 0, clusters = 0;
    check(cudaGetDevice(&device), "device");
    check(cudaDeviceGetAttribute(&clusters, cudaDevAttrClusterLaunch, device), "cluster support");
    // Ada must take the CPU-checked fallback. Cluster devices must exercise the fused comparison.
    if (any_fused != (clusters != 0)) {
        std::printf("  top_prob: cluster support %d, fused launch %d\n", clusters, (int) any_fused);
        ++bad;
    }
    cudaStreamDestroy(s);
    return bad;
}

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
    bad += top_prob_parity();

    std::printf("\nsampler: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("sampler_parity OK\n");
    return 0;
}
