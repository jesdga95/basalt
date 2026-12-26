// The arena's zeroing is finished when open returns: a copy queued right after it on a non-blocking stream, which is
// not ordered against the default stream, is still there once both streams are drained.  Needs a CUDA device (exits 77
// without one).
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/gpu_mem_info.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    constexpr int64_t kBlob = 1 << 20, kMaxSlots = 4096, kCopied = 64;
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return 1;
    // a large arena, so that its zeroing is still running when the first copies are queued
    const int64_t slots = std::min<int64_t>(kMaxSlots, (int64_t) (free_b / 2) / kBlob);
    if (slots < kCopied) {
        std::puts("too little free VRAM: skipped");
        return 77;
    }
    uint8_t* host = nullptr;
    cudaStream_t stream = nullptr;
    if (cudaMallocHost(&host, (size_t) kBlob) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "setup failed\n");
        return 1;
    }
    std::fill(host, host + kBlob, (uint8_t) 0xA5);
    int bad = 0;
    for (int sized = 0; sized < 2; ++sized) {
        std::string err;
        basalt::core::ExpertCache cache;
        const bool ok = sized ? cache.open_sized(std::vector<int64_t>((size_t) slots, kBlob), 1, slots, err)
                              : cache.open(slots, 1, slots, kBlob, err);
        if (!ok) {
            std::fprintf(stderr, "open: %s\n", err.c_str());
            return 1;
        }
        // the last slots: the zeroing reaches them last
        for (int64_t s = slots - kCopied; s < slots; ++s) {
            if (cudaMemcpyAsync(cache.device_slot((int32_t) s), host, (size_t) kBlob, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                std::fprintf(stderr, "copy failed\n");
                return 1;
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) return 1;
        int lost = 0;
        for (int64_t s = slots - kCopied; s < slots; ++s)
            if (!cache.verify_slot((int32_t) s, host, err, kBlob)) ++lost;
        if (lost > 0)
            std::fprintf(stderr, "%s cache: %d of %lld copied slots were overwritten\n", sized ? "sized" : "uniform", lost,
                         (long long) kCopied);
        bad += lost;
    }
    cudaStreamDestroy(stream);
    cudaFreeHost(host);
    if (bad > 0) return 1;
    std::puts("expert cache zeroing order: uniform and sized caches passed");
    return 0;
}
