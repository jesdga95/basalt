// tests/core/device_copy_test.cpp - device_copy's promise: its bytes are on the card when it returns, so work started at
// once on a non-blocking stream reads them.  The read is a copy back on such a stream: it needs no turn on the card's
// compute engine, so it also overtakes a pending upload while other programs keep the card busy.
#include "basalt/core/device_copy.hpp"

#include <cstdio>
#include <vector>

int main() {
    constexpr size_t kWords = size_t(1) << 18;
    constexpr int kTries = 200;
    cudaStream_t st = nullptr;
    unsigned *dev = nullptr, *out = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&dev), kWords * 4) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void**>(&out), 4, cudaHostAllocDefault) != cudaSuccess) {
        std::printf("setup failed\n");
        return 1;
    }
    std::vector<unsigned> h(kWords, 0);
    int stale = 0;
    for (unsigned t = 1; t <= kTries; ++t) {
        h.back() = t;
        if (basalt::core::device_copy(dev, h.data(), kWords * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpyAsync(out, dev + kWords - 1, 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess)
            return 1;
        stale += *out != t;
        if (cudaDeviceSynchronize() != cudaSuccess) return 1;
    }
    std::printf("device_copy then a read on a non-blocking stream: %d of %d read the old word\n", stale, kTries);
    cudaFree(dev);
    cudaFreeHost(out);
    cudaStreamDestroy(st);
    return stale != 0;
}
