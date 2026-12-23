// router_logits_bf16 on a prompt chunk (the many-token kernel) against the same call a few tokens at a time (the
// one-row kernel) and against router_logits with the same weights as fp32, both bitwise, and against a double precision
// sum (every output of a small chunk, a spread sample of a large one: max abs error, and max error relative to the sum of the absolute terms). Each chunk's logits also
// print a checksum, to compare two builds of the kernel. --embd N picks the width (3072 default, 5120 the other many-token
// kernel); --bench T [--reps N] times a T-token call.
#include "basalt/kernels/router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    float next() {   // uniform in [-1, 1)
        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
        return (float) ((s >> 40) & 0xffffff) / 8388608.0f - 1.0f;
    }
};

}  // namespace

int main(int argc, char** argv) {
    int dev_n = 0;
    if (cudaGetDeviceCount(&dev_n) != cudaSuccess || dev_n == 0) {
        std::printf("router_logits_parity: no CUDA device\n");
        return 77;
    }
    basalt::kernels::RouterArgs a;
    a.n_embd = 3072, a.n_expert = 512, a.k = 10;
    int bench_t = 0, reps = 20;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bench") && i + 1 < argc) bench_t = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--embd") && i + 1 < argc) a.n_embd = std::atoi(argv[++i]);
    }
    const int E = a.n_embd, NE = a.n_expert;
    const std::vector<int> sizes = bench_t ? std::vector<int>{bench_t} : std::vector<int>{1, 7, 64, 65, 100, 255, 256, 511, 512, 1000, 1024, 1500, 4095, 4096, 4099, 14800};
    int max_t = 0;
    for (int t : sizes) max_t = std::max(max_t, t);

    Rng rng;
    std::vector<float> x((size_t) max_t * E);
    for (float& v : x) v = rng.next() * 4.0f;   // rows past a norm: a few units wide, so the sums have cancellation
    std::vector<uint16_t> g((size_t) NE * E);
    for (uint16_t& v : g) v = to_bf16(rng.next() * 0.05f);

    std::vector<float> g32(g.size());
    for (size_t i = 0; i < g.size(); ++i) g32[i] = from_bf16(g[i]);
    float *dx = nullptr, *dl = nullptr, *dr = nullptr, *dg32 = nullptr;
    uint16_t* dg = nullptr;
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&dg, g.size() * 2);
    cudaMalloc(&dg32, g32.size() * 4);
    cudaMalloc(&dl, (size_t) max_t * NE * 4);
    cudaMalloc(&dr, (size_t) max_t * NE * 4);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dg, g.data(), g.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dg32, g32.data(), g32.size() * 4, cudaMemcpyHostToDevice);
    cudaStream_t s;
    cudaStreamCreate(&s);

    int failures = 0;
    for (int t : sizes) {
        cudaMemset(dl, 0xff, (size_t) t * NE * 4);
        cudaMemset(dr, 0xff, (size_t) t * NE * 4);
        basalt::kernels::router_logits_bf16(dx, dg, t, a, dl, s);
        for (int t0 = 0; t0 < t; t0 += 8)   // fewer than 64 tokens a call: the one-row kernel
            basalt::kernels::router_logits_bf16(dx + (size_t) t0 * E, dg, std::min(8, t - t0), a, dr + (size_t) t0 * NE, s);
        std::vector<float> ref((size_t) t * NE);
        cudaStreamSynchronize(s);
        cudaMemcpy(ref.data(), dr, ref.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<float> got32((size_t) t * NE);
        cudaMemset(dr, 0xff, (size_t) t * NE * 4);
        basalt::kernels::router_logits(dx, dg32, t, a, dr, s);   // the fp32 kernels' many-token path, same weights
        cudaStreamSynchronize(s);
        cudaMemcpy(got32.data(), dr, got32.size() * 4, cudaMemcpyDeviceToHost);
        cudaStreamSynchronize(s);
        if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
            std::printf("router_logits_parity: T=%d: CUDA error: %s\n", t, cudaGetErrorString(err));
            return 1;
        }
        std::vector<float> got((size_t) t * NE);
        cudaMemcpy(got.data(), dl, got.size() * 4, cudaMemcpyDeviceToHost);
        const bool same = std::memcmp(got.data(), ref.data(), got.size() * 4) == 0 && std::memcmp(got.data(), got32.data(), got.size() * 4) == 0;
        // against a double precision sum: every output of a chunk of up to 256 tokens, else 4,096 spread over the chunk
        const bool all = (size_t) t * NE <= 131072;
        const size_t n_ref = all ? (size_t) t * NE : 4096;
        double max_abs = 0, max_rel = 0;
        for (size_t i = 0; i < n_ref; ++i) {
            const size_t tt = all ? i / NE : (size_t) ((uint64_t) i * 2654435761u % (uint64_t) t);
            const size_t e = all ? i % NE : (size_t) ((uint64_t) i * 40503u % (uint64_t) NE);
            double d = 0, l1 = 0;
            for (int c = 0; c < E; ++c) {
                const double term = (double) from_bf16(g[e * E + c]) * (double) x[tt * E + c];
                d += term;
                l1 += std::fabs(term);
            }
            const double abs_err = std::fabs((double) got[tt * NE + e] - d);
            max_abs = std::max(max_abs, abs_err);
            max_rel = std::max(max_rel, abs_err / l1);   // relative to the sum of the absolute terms, the scale of a dot product's rounding error
        }
        uint64_t sum = 1469598103934665603ull;   // FNV-1a of the chunk's logits, to compare two builds of the test
        for (const float v : got) {
            uint32_t u;
            std::memcpy(&u, &v, 4);
            for (int b = 0; b < 4; ++b) sum = (sum ^ ((u >> (8 * b)) & 0xffu)) * 1099511628211ull;
        }
        const bool ok = same && max_rel < 1e-6;   // about 16 fp32 roundings of the sum of the absolute terms
        std::printf("router_logits_parity: T=%5d: %s with the one-row kernel and the fp32 gate; vs double over %zu outputs: max abs %.2e max rel %.2e %s; fnv %016llx\n",
                    t, same ? "bitwise equal" : "DIFFERENT", n_ref, max_abs, max_rel, ok ? "ok" : "FAIL", (unsigned long long) sum);
        failures += !ok;
    }
    if (bench_t) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int i = 0; i < 3; ++i) basalt::kernels::router_logits_bf16(dx, dg, bench_t, a, dl, s);
        cudaEventRecord(e0, s);
        for (int i = 0; i < reps; ++i) basalt::kernels::router_logits_bf16(dx, dg, bench_t, a, dl, s);
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        const double us = 1e3 * ms / reps, fma = (double) bench_t * NE * E;
        std::printf("bench router_logits_bf16 T=%d n_expert=%d n_embd=%d: %.1f us/call, %.1f TFMA/s (%.1f TFLOP/s), x %.0f GB/s\n", bench_t,
                    NE, E, us, fma / us * 1e-6, 2 * fma / us * 1e-6, (double) bench_t * E * 4 / us * 1e-3);
    }
    std::printf("router_logits_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
