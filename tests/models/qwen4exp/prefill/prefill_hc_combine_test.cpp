// Compare the FP8 prefill read with a separately combined BF16 branch.
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
constexpr int N = 2048, D = 4 * N;
void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
        std::exit(2);
    }
}

template <class T>
struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, sizeof(T) * n)); }
    explicit Buffer(const std::vector<T>& data) : Buffer(data.size()) { put(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    void put(const std::vector<T>& data) { check(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) const {
        std::vector<T> result(n);
        check(cudaMemcpy(result.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }
};

float value(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

bool compare(int rows, int picks) {
    using namespace basalt::prefill;
    std::mt19937 rng(40807 + rows + picks);
    auto sample = [&] { return (int(rng() & 65535) - 32768) / 32768.f; };
    std::vector<uint16_t> residual(rows * D), projection(4 * D), experts(rows * picks * N), shared(rows * N), branch(rows * N);
    std::vector<float> gates(rows, 0), norm(D), weights(rows * picks), injection(4 * rows);
    std::vector<int32_t> slot(rows * picks);
    for (auto v : {&residual, &projection, &experts, &shared})
        for (auto& h : *v) h = bf16(sample());
    for (auto v : {&norm, &weights, &injection})
        for (auto& x : *v) x = sample();
    std::iota(slot.begin(), slot.end(), 0);
    std::shuffle(slot.begin(), slot.end(), rng);

    // With all gate logits zero, the shared expert has weight exactly 1/2.
    for (int t = 0; t < rows; ++t) {
        for (int j = 0; j < N; ++j) {
            float sum = 0;
            for (int k = t * picks; k < (t + 1) * picks; ++k)
                sum = std::fma(weights[k], value(experts[slot[k] * N + j]), sum);
            branch[t * N + j] = bf16(std::fma(0.5f, value(shared[t * N + j]), sum));
        }
    }

    Buffer<uint16_t> r(residual), w(projection), m(experts), sh(shared), bo(branch);
    Buffer<float> g(gates), wn(norm), wt(weights), inj(injection), rs(4 * rows), xs(rows);
    Buffer<int32_t> sl(slot);
    Buffer<uint8_t> xq(rows * D);
    HcCombine cb{m.p, sl.p, wt.p, sh.p, g.p, picks};
    auto run = [&](bool fused) {
        r.put(residual);
        inj.put(injection);
        hc_read_f8(r.p, fused ? nullptr : bo.p, inj.p, wn.p, w.p, 1.e-6f, rs.p, xq.p, xs.p, rows, nullptr,
                   fused ? &cb : nullptr);
        check(cudaGetLastError());
        std::vector<uint8_t> result;
        auto append = [&](const auto& data) {
            const auto* start = reinterpret_cast<const uint8_t*>(data.data());
            result.insert(result.end(), start, start + data.size() * sizeof(data[0]));
        };
        append(r.get(rows * D));
        append(inj.get(4 * rows));
        append(rs.get(4 * rows));
        append(xq.get(rows * D));
        append(xs.get(rows));
        return result;
    };
    const auto reference = run(false);
    return reference == run(true);
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    for (int k : {1, 7, 8, 9, 16})
        for (int t : {1, 17, 129})
            if (!compare(t, k)) {
                std::fprintf(stderr, "prefill HC mismatch for %d picks and %d rows\n", k, t);
                return 1;
            }
    std::puts("prefill HC combine bitwise in 15 cases");
    return 0;
}
