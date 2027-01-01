// Compare one worker's weighted expert sum with the same ordered FP32 operations on the host.
#include "basalt/core/expert_prefill_gpu.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t count) { check(cudaMalloc(&data, count * sizeof(T))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const std::vector<T>& v) { check(cudaMemcpy(data, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
};

bool run(int tokens, int width, bool bench) {
    constexpr int picks = 6;
    const int routes = tokens * picks;
    std::vector<int32_t> map(routes);
    std::vector<float> weights(routes), rows((size_t) routes * width), got((size_t) tokens * width);
    int used = 0;
    for (int i = 0; i < routes; ++i) {
        // Empty, partial and full local contributions, with rows out of routing order.
        const int local = i / picks % 3;
        map[i] = local == 0 || (local == 1 && i % 2) ? -1 : routes - 1 - used++;
        weights[i] = (i % 11 + 1) / 13.f;
    }
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = (int(i % 101) - 50) / 53.f;
    Buffer<int32_t> ids(routes);
    Buffer<float> x(rows.size()), w(routes), y(got.size());
    ids.upload(map);
    x.upload(rows);
    w.upload(weights);
    auto launch = [&] {
        basalt::core::expert_prefill_partial(x.data, ids.data, w.data, tokens, picks, width, y.data, nullptr);
    };
    launch();
    check(cudaGetLastError());
    check(cudaMemcpy(got.data(), y.data, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int t = 0; t < tokens; ++t) {
        for (int col = 0; col < width; ++col) {
            float ref = 0;
            for (int i = t * picks; i < (t + 1) * picks; ++i)
                if (map[i] >= 0) ref = std::fma(weights[i], rows[(size_t) map[i] * width + col], ref);
            if (ref != got[(size_t) t * width + col]) {
                std::fprintf(stderr, "partial sum mismatch at token %d, column %d\n", t, col);
                return false;
            }
        }
    }
    if (bench) {
        constexpr int reps = 100;
        cudaEvent_t start, stop;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
        check(cudaEventRecord(start));
        for (int i = 0; i < reps; ++i) launch();
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start, stop));
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(stop));
        const double us = ms * 1000. / reps;
        const size_t bytes = (size_t) (used + tokens) * width * sizeof(float);
        std::printf("%d x %d, %.3f us, %.2f GB/s (row reads + output writes)\n", tokens, width, us, bytes / us / 1000.);
    }
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    const bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    return run(7, 257, bench) && run(1024, 5120, bench) ? 0 : 1;
}
