// The wide sampler (a list longer than 64: top_k 0 or above 64) with a seed and a draw index of its own for every row
// (`row_seeds`, `row_counters`) against the one-row call of each row with that seed and counter: the same token for every
// row, bit for bit, over random logits, seeds and counters and several param sets (a few rows also against the CPU reference
// of sampler_parity); --bench also times N one-row calls
// against the one batched call (one-row, batched, batched, one-row).
#include "basalt/kernels/sampler.hpp"
#include "sampler_parity.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using basalt::kernels::SamplerParams;

namespace {

struct Set {
    const char* name;
    int top_k;
    float top_p, min_p, temperature;
};

}  // namespace

int main(int argc, char** argv) {
    int dev_n = 0;
    if (cudaGetDeviceCount(&dev_n) != cudaSuccess || dev_n == 0) {
        std::printf("sampler_rows_wide_parity: no CUDA device\n");
        return 77;
    }
    int V = 262144, trials = 30, reps = 40;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bench")) bench = true;
        else if (!std::strcmp(argv[i], "--vocab") && i + 1 < argc) V = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--trials") && i + 1 < argc) trials = std::atoi(argv[++i]);
    }
    const std::vector<int> row_counts = {1, 2, 3, 8, 11, 16, 32, 64};
    const std::vector<Set> sets = {{"top_k 0, top_p 0.95, t 1.0", 0, 0.95f, 0.0f, 1.0f},
                                   {"top_k 0, top_p 1, min_p 0.05, t 0.7", 0, 1.0f, 0.05f, 0.7f},
                                   {"top_k 200, top_p 0.9, t 1.0", 200, 0.9f, 0.0f, 1.0f}};
    const int RMAX = *std::max_element(row_counts.begin(), row_counts.end());
    cudaStream_t s;
    cudaStreamCreate(&s);
    if (!basalt::kernels::sampler_wide_reserve(V, s)) {
        std::printf("sampler_rows_wide_parity: no memory for the wide path\n");
        return 77;
    }
    float* d_l = nullptr;
    int *d_ref = nullptr, *d_out = nullptr;
    uint64_t *d_seed = nullptr, *d_ctr = nullptr;
    cudaMalloc(&d_l, (size_t) RMAX * V * 4);
    cudaMalloc(&d_ref, RMAX * 4);
    cudaMalloc(&d_out, RMAX * 4);
    cudaMalloc(&d_seed, RMAX * 8);
    cudaMalloc(&d_ctr, RMAX * 8);
    std::mt19937_64 rng(12345);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> h((size_t) RMAX * V);
    std::vector<uint64_t> seeds(RMAX), ctrs(RMAX);
    int failures = 0;
    for (const Set& st : sets) {
        for (int R : row_counts) {
            long same = 0, total = 0, ref_same = 0, ref_total = 0;
            for (int tr = 0; tr < trials; ++tr) {
                for (float& v : h) v = nd(rng);
                for (int t = 0; t < R; ++t) {   // a few exact ties at the top of some rows: the stable order must hold
                    if (tr % 3 == 0) {
                        const int a = (int) (rng() % V), b = (int) (rng() % V);
                        h[(size_t) t * V + a] = h[(size_t) t * V + b] = 12.0f;
                    }
                    seeds[t] = rng();
                    ctrs[t] = rng() % 1000000;
                }
                cudaMemcpy(d_l, h.data(), (size_t) R * V * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_seed, seeds.data(), R * 8, cudaMemcpyHostToDevice);
                cudaMemcpy(d_ctr, ctrs.data(), R * 8, cudaMemcpyHostToDevice);
                SamplerParams p;
                p.top_k = st.top_k, p.top_p = st.top_p, p.min_p = st.min_p, p.temperature = st.temperature;
                for (int t = 0; t < R; ++t) {
                    SamplerParams one = p;
                    one.seed = seeds[t];
                    one.counter = ctrs[t];
                    basalt::kernels::sample_tokens(d_l + (size_t) t * V, 1, V, nullptr, 0, one, d_ref + t, s);
                }
                SamplerParams all = p;
                all.row_seeds = d_seed;
                all.row_counters = d_ctr;
                basalt::kernels::sample_tokens(d_l, R, V, nullptr, 0, all, d_out, s);
                cudaStreamSynchronize(s);
                std::vector<int> a(R), b(R);
                cudaMemcpy(a.data(), d_ref, R * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(b.data(), d_out, R * 4, cudaMemcpyDeviceToHost);
                for (int t = 0; t < R; ++t) same += a[t] == b[t], ++total;
                if (tr % 5 == 0)
                    for (int t = 0; t < R && t < 2; ++t) {   // the CPU reference of the wide path, for a few rows
                        SamplerParams one = p;
                        one.seed = seeds[t];
                        one.counter = ctrs[t];
                        const std::vector<float> row(h.begin() + (size_t) t * V, h.begin() + (size_t) (t + 1) * V);
                        ref_same += sampler_parity_test::sampled_reference(row, {}, one, 0) == b[t], ++ref_total;
                    }
            }
            const cudaError_t e = cudaGetLastError();
            const bool ok = same == total && ref_same == ref_total && e == cudaSuccess;
            std::printf("sampler_rows_wide_parity: %-38s rows %2d: %ld of %ld picks identical to the one-row calls, "
                        "%ld of %ld to the CPU reference %s\n",
                        st.name, R, same, total, ref_same, ref_total, ok ? "ok" : "FAIL");
            failures += !ok;
            if (bench && R > 1) {
                SamplerParams p;
                p.top_k = st.top_k, p.top_p = st.top_p, p.min_p = st.min_p, p.temperature = st.temperature;
                SamplerParams all = p;
                all.row_seeds = d_seed;
                all.row_counters = d_ctr;
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                const auto time_one = [&]() {   // R one-row calls, reps times: ms for the R
                    cudaEventRecord(e0, s);
                    for (int r = 0; r < reps; ++r)
                        for (int t = 0; t < R; ++t) {
                            SamplerParams one = p;
                            one.seed = seeds[t];
                            one.counter = ctrs[t] + r;
                            basalt::kernels::sample_tokens(d_l + (size_t) t * V, 1, V, nullptr, 0, one, d_ref + t, s);
                        }
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    return ms / reps;
                };
                const auto time_all = [&]() {   // one batched call over the R rows, reps times: ms per call
                    cudaEventRecord(e0, s);
                    for (int r = 0; r < reps; ++r) basalt::kernels::sample_tokens(d_l, R, V, nullptr, 0, all, d_out, s);
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    return ms / reps;
                };
                (void) time_one(), (void) time_all();   // warm both, then one-row, batched, batched, one-row
                const float a1 = time_one(), b1 = time_all(), b2 = time_all(), a2 = time_one();
                std::printf("bench %-38s rows %2d: one-row calls %.3f and %.3f ms, one batched call %.3f and %.3f ms (%.2fx)\n",
                            st.name, R, a1, a2, b1, b2, (a1 + a2) / (b1 + b2));
            }
        }
    }
    {   // greedy rows with the row arrays set: the arrays are ignored and each row is its one-row greedy pick
        const int R = 5;
        std::vector<int> a(R), b(R);
        for (float& v : h) v = nd(rng);
        for (int t = 0; t < R; ++t) seeds[t] = rng(), ctrs[t] = rng() % 1000000;
        cudaMemcpy(d_l, h.data(), (size_t) R * V * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_seed, seeds.data(), R * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ctr, ctrs.data(), R * 8, cudaMemcpyHostToDevice);
        SamplerParams p;
        p.greedy = true;
        p.temperature = 0.0f;
        for (int t = 0; t < R; ++t) basalt::kernels::sample_tokens(d_l + (size_t) t * V, 1, V, nullptr, 0, p, d_ref + t, s);
        p.row_seeds = d_seed;
        p.row_counters = d_ctr;
        basalt::kernels::sample_tokens(d_l, R, V, nullptr, 0, p, d_out, s);
        cudaStreamSynchronize(s);
        cudaMemcpy(a.data(), d_ref, R * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_out, R * 4, cudaMemcpyDeviceToHost);
        const bool ok = a == b && cudaGetLastError() == cudaSuccess;
        std::printf("sampler_rows_wide_parity: greedy rows with the row arrays set: %s\n", ok ? "ok" : "FAIL");
        failures += !ok;
    }
    {   // row_offsets (a tree's depths) over more rows than one wide pass takes: row t draws at counter + offsets[t]
        const int R = 19;
        std::vector<int32_t> offs(R);
        int32_t* d_off = nullptr;
        cudaMalloc(&d_off, R * 4);
        long same = 0, total = 0;
        for (int tr = 0; tr < trials; ++tr) {
            for (float& v : h) v = nd(rng);
            for (int t = 0; t < R; ++t) offs[t] = (int32_t) (rng() % 5);
            cudaMemcpy(d_l, h.data(), (size_t) R * V * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_off, offs.data(), R * 4, cudaMemcpyHostToDevice);
            SamplerParams p;
            p.top_k = 0, p.top_p = 0.95f, p.temperature = 1.0f;
            p.seed = rng();
            p.counter = rng() % 1000000;
            for (int t = 0; t < R; ++t) {
                SamplerParams one = p;
                one.counter = p.counter + (uint64_t) offs[t];
                basalt::kernels::sample_tokens(d_l + (size_t) t * V, 1, V, nullptr, 0, one, d_ref + t, s);
            }
            SamplerParams all = p;
            all.row_offsets = d_off;
            basalt::kernels::sample_tokens(d_l, R, V, nullptr, 0, all, d_out, s);
            cudaStreamSynchronize(s);
            std::vector<int> a(R), b(R);
            cudaMemcpy(a.data(), d_ref, R * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), d_out, R * 4, cudaMemcpyDeviceToHost);
            for (int t = 0; t < R; ++t) same += a[t] == b[t], ++total;
        }
        cudaFree(d_off);
        const bool ok = same == total && cudaGetLastError() == cudaSuccess;
        std::printf("sampler_rows_wide_parity: row_offsets over %d rows: %ld of %ld picks identical to the one-row calls %s\n", R,
                    same, total, ok ? "ok" : "FAIL");
        failures += !ok;
    }
    std::printf("sampler_rows_wide_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
