// prefill_ple_warm_race_test - the PLE product warm-up must not run out of band.  1. a warm-up for a new row count
// blocks its caller until the cuBLAS kernel is loaded (the pre-fix implementation returned at once, leaving the work
// on an async thread);  2. on Linux the warm-up spawns no thread;  3. warm-ups on a worker thread beside driver
// traffic on the main thread - the prompt read beside decode - complete without the driver stalling.
// Exit 77 without a CUDA device or with too little free VRAM for the warm-up buffers.
#include "basalt/models/qwen4exp/prefill/gemm.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>

#if defined(__linux__)
#include <dirent.h>

namespace {
int thread_count() {
    DIR* d = opendir("/proc/self/task");
    if (d == nullptr) return -1;
    int n = 0;
    while (dirent* e = readdir(d))
        if (e->d_name[0] != '.') ++n;
    closedir(d);
    return n;
}
}  // namespace
#endif

int main() {
    int failures = 0;
    auto check = [&](const char* name, bool ok) {
        std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
        if (!ok) ++failures;
    };

    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    if (cudaSetDevice(0) != cudaSuccess) return 77;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 77;
    if (free_b < (size_t{3} << 30)) {
        std::printf("SKIP: %zu MiB free; the warm-up buffers need more\n", free_b >> 20);
        return 77;
    }
    cudaDeviceSynchronize();  // the first call in a process pays the library load; keep it out of the timings

    // Primer: settle any lazily-spawned cuBLAS/driver-internal threads before counting threads.
    basalt::prefill::Gemm::warm_ple_products(256);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    // 1. The warm-up blocks its caller.
    const int64_t rows = 17000;
#if defined(__linux__)
    const int threads_before = thread_count();
#endif
    const auto t0 = std::chrono::steady_clock::now();
    basalt::prefill::Gemm::warm_ple_products(rows);
    const double warm_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("warm-up of %lld rows took %.1f ms\n", (long long) rows, warm_ms);
    check("the warm-up runs on the calling thread (blocks until done)", warm_ms >= 3.0);

    const auto t1 = std::chrono::steady_clock::now();
    basalt::prefill::Gemm::warm_ple_products(rows);
    const double dedup_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    check("a repeated row count is deduplicated", dedup_ms * 4.0 < warm_ms);

#if defined(__linux__)
    // 2. No warm-up thread outlives the call.
    const int threads_after = thread_count();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    check("no warm-up thread is spawned", threads_after == threads_before && thread_count() == threads_before);
#endif

    // 3. Warm-ups on one thread beside driver traffic on another.  Each shape is new, so every call is a real
    // warm-up; the main thread keeps submitting work while the worker warms.
    cudaStream_t st = nullptr;
    uint8_t* probe = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc((void**) &probe, 4096) != cudaSuccess) {
        (void) cudaGetLastError();
        return failures != 0 ? 1 : 77;
    }
    std::atomic<bool> worker_done{false};
    std::thread worker([&] {
        for (int64_t r = 2000; r < 2000 + 100 * 97; r += 97) basalt::prefill::Gemm::warm_ple_products(r);
        worker_done.store(true);
    });
    for (int i = 0; i < 5000 && !worker_done.load(); ++i) {
        cudaMemsetAsync(probe, 0, 4096, st);
        cudaStreamSynchronize(st);
    }
    worker.join();
    cudaDeviceSynchronize();
    cudaFree(probe);
    cudaStreamDestroy(st);
    check("warm-ups beside driver traffic complete", worker_done.load());

    return failures != 0;
}
