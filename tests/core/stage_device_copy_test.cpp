// Regression: the no-P2P staging fallback in the loader must propagate a failed
// device switch instead of leaving the destination silently unfilled (PR #5775 review).
#include "basalt/core/loader.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {
int g_fail = 0;
#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                                \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)
}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("stage_device_copy_test: no CUDA device, skipping\n");
        return 77;   // CTest SKIP_RETURN_CODE
    }
    constexpr size_t kLen = 4096;
    std::vector<uint8_t> host(kLen);
    for (size_t i = 0; i < kLen; ++i) host[i] = (uint8_t) (i * 7 + 3);

    uint8_t* src = nullptr;
    uint8_t* dst = nullptr;
    CHECK(cudaSetDevice(0) == cudaSuccess);
    CHECK(cudaMalloc(&src, kLen) == cudaSuccess);
    CHECK(cudaMalloc(&dst, kLen) == cudaSuccess);
    CHECK(cudaMemcpy(src, host.data(), kLen, cudaMemcpyHostToDevice) == cudaSuccess);

    // A failed device switch must surface as an error, not a silent skip.
    int switches = 0;
    const cudaError_t e = basalt::core::stage_device_copy(
        src, dst, kLen, 0, 0, [&switches](int) { ++switches; return cudaErrorInvalidDevice; });
    CHECK(e == cudaErrorInvalidDevice);
    CHECK(switches == 1);
    CHECK(cudaGetLastError() == cudaSuccess);   // staging freed, no sticky error left

    // Happy path: same-device staging copies the bytes.
    std::memset(host.data(), 0, kLen);
    const cudaError_t ok = basalt::core::stage_device_copy(
        src, dst, kLen, 0, 0, [](int d) { return cudaSetDevice(d); });
    CHECK(ok == cudaSuccess);
    CHECK(cudaMemcpy(host.data(), dst, kLen, cudaMemcpyDeviceToHost) == cudaSuccess);
    std::vector<uint8_t> expect(kLen);
    for (size_t i = 0; i < kLen; ++i) expect[i] = (uint8_t) (i * 7 + 3);
    CHECK(std::memcmp(host.data(), expect.data(), kLen) == 0);

    cudaFree(src);
    cudaFree(dst);
    if (g_fail == 0) std::printf("stage_device_copy_test: ok\n");
    return g_fail ? 1 : 0;
}