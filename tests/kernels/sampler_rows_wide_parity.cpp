// The wide sampler (a list longer than 64: top_k 0 or above 64) with a seed and a draw index of its own for every row
// (`row_seeds`, `row_counters`) against the one-row call of each row with that seed and counter: the same token for every
// row, bit for bit, over random logits, seeds and counters and several param sets; --bench also times N one-row calls
// against the one batched call (one-row, batched, batched, one-row).
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/sampler_compact.hpp"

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
    int V = 262144, trials = 12, reps = 40;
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
    const int RMAX = std::max(*std::max_element(row_counts.begin(), row_counts.end()), 128);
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
            long same = 0, total = 0;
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
            }
            const cudaError_t e = cudaGetLastError();
            const bool ok = same == total && e == cudaSuccess;
            std::printf("sampler_rows_wide_parity: %-38s rows %2d: %ld of %ld picks identical to the one-row calls %s\n", st.name, R,
                        same, total, ok ? "ok" : "FAIL");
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
    if (V == 262144) {   // compact min_p, nucleus, and bounded top_k samplers with per-row seeds/counters up to 128 rows
        const size_t scr_bytes = (size_t) 128 * 3072 * sizeof(float);
        void* d_scr = nullptr;
        const bool scr_ok = cudaMalloc(&d_scr, scr_bytes) == cudaSuccess;
        if (!scr_ok) {
            std::printf("sampler_rows_wide_parity: compact scratch cudaMalloc failed\n");
            failures += 1;
        } else {
            SamplerParams rej;
            rej.top_k = 200, rej.top_p = 0.9f, rej.temperature = 0.9f;
            rej.row_seeds = d_seed, rej.row_counters = d_ctr;
            if (basalt::kernels::try_sample_compact(d_l, 1, V, rej, d_out, d_scr, scr_bytes, s)) {
                std::printf("sampler_rows_wide_parity: compact unexpectedly accepted top_k=200 FAIL\n");
                failures += 1;
            }
            const std::vector<int> c_rows = {1, 8, 16, 21, 32, 64, 128};
            const struct {
                const char* name;
                int top_k;
                float top_p, min_p, temp;
                bool force_ovf;
            } c_sets[] = {{"min_p=0.005", 0, 1.0f, 0.005f, 0.8f, true},
                          {"nucleus top_p=0.9 min_p=0.005", 0, 0.9f, 0.005f, 0.9f, false},
                          {"top_k=64", 64, 0.9f, 0.0f, 0.9f, false}};
            for (const auto& cs : c_sets) {
                long same = 0, total = 0;
                int ovf_seen = 0, bad_neg = 0;
                for (int R : c_rows) {
                    for (int tr = 0; tr < 4; ++tr) {
                        for (float& v : h) v = nd(rng);
                        for (int t = 0; t < R; ++t) {
                            if (cs.force_ovf && tr == 3 && t == R / 2) {
                                for (int v = 0; v < 1200; ++v) h[(size_t) t * V + v] = 20.0f;   // force overflow > 1024
                            } else if (tr % 2 == 0) {
                                const int a = (int) (rng() % V), b = (int) (rng() % V);
                                h[(size_t) t * V + a] = h[(size_t) t * V + b] = 14.0f;
                            } else if (cs.min_p > 0.f) {
                                // Keep random min_p rows comfortably below the 1024-candidate compact cap.
                                h[(size_t) t * V + (int) (rng() % V)] = 14.5f;
                            }
                            seeds[t] = rng();
                            ctrs[t] = rng() % 1000000;
                        }
                        cudaMemcpy(d_l, h.data(), (size_t) R * V * 4, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_seed, seeds.data(), R * 8, cudaMemcpyHostToDevice);
                        cudaMemcpy(d_ctr, ctrs.data(), R * 8, cudaMemcpyHostToDevice);
                        cudaMemsetAsync(d_out, 0xfe, R * 4, s);
                        SamplerParams p;
                        p.top_k = cs.top_k, p.top_p = cs.top_p, p.min_p = cs.min_p, p.temperature = cs.temp;
                        p.row_seeds = d_seed;
                        p.row_counters = d_ctr;
                        if (cs.top_k > 0 && cs.top_k <= 64) {
                            // sample_tokens rejects row_seeds/row_counters on the narrow path (list <= 64).
                            for (int t = 0; t < R; ++t) {
                                SamplerParams one = p;
                                one.seed = seeds[t];
                                one.counter = ctrs[t];
                                one.row_seeds = nullptr;
                                one.row_counters = nullptr;
                                basalt::kernels::sample_tokens(d_l + (size_t) t * V, 1, V, nullptr, 0, one, d_ref + t, s);
                            }
                        } else {
                            basalt::kernels::sample_tokens(d_l, R, V, nullptr, 0, p, d_ref, s);
                        }
                        const bool took = basalt::kernels::try_sample_compact(d_l, R, V, p, d_out, d_scr, scr_bytes, s);
                        cudaStreamSynchronize(s);
                        std::vector<int> a(R), b(R);
                        cudaMemcpy(a.data(), d_ref, R * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(b.data(), d_out, R * 4, cudaMemcpyDeviceToHost);
                        for (int t = 0; t < R; ++t) {
                            if (!took) continue;
                            if (cs.force_ovf && tr == 3 && t == R / 2) {
                                ovf_seen += (b[t] < 0);
                                continue;
                            }
                            if (b[t] < 0) {
                                ++bad_neg;
                                continue;
                            }
                            same += (a[t] == b[t]);
                            ++total;
                        }
                        failures += !took;
                    }
                }
                const int want_ovf = cs.force_ovf ? (int) c_rows.size() : 0;
                const bool ok = same == total && ovf_seen == want_ovf && bad_neg == 0 && cudaGetLastError() == cudaSuccess;
                std::printf("sampler_rows_wide_parity: compact %s per-row seeds (1..128 rows): %ld of %ld ok, overflow %d/%d, bad_neg %d %s\n",
                            cs.name, same, total, ovf_seen, want_ovf, bad_neg, ok ? "ok" : "FAIL");
                failures += !ok;
            }
            cudaFree(d_scr);
        }
    }
    std::printf("sampler_rows_wide_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
