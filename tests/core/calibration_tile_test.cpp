// tests/core/calibration_tile_test.cpp - core::calibrate_gemm_validate: the
// mma.m16n8k16 calibration tile against a host reference at the prefill shape
// (M=2048), the decode shape (M=16, a partial CTA: one of the block's two warp
// row groups is out of range), and the partial-tile edges. Needs a CUDA
// device; skips (77) without one. Runs on every visible card.
#include "basalt/core/device.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <string>

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        (void) cudaGetLastError();
        std::puts("no CUDA device: skipped");
        return 77;
    }
    struct Shape {
        int M, N, K;
        const char* what;
    };
    const Shape shapes[] = {
        {2048, 32, 64, "prefill M=2048 (full CTA grid)"},
        {16, 32, 64, "decode M=16 (partial CTA; second warp row group out of range)"},
        {16, 16, 16, "M=16, N=16, K=16 (single tile, half the block idle)"},
        {17, 24, 40, "M=17, N=24, K=40 (partial M, N and K tiles)"},
        {1, 8, 16, "M=1, N=8 (smallest tile)"},
        {33, 40, 80, "M=33, N=40, K=80 (one row past the CTA)"},
    };
    int fails = 0;
    int original = -1, current = -1;
    if (cudaGetDevice(&original) != cudaSuccess) return 1;
    if (basalt::core::calibrate_rows_per_sec(n, 1536, 1536) != 0.0 ||
        cudaGetLastError() != cudaSuccess || cudaGetDevice(&current) != cudaSuccess || current != original) {
        std::puts("FAIL invalid calibration device left CUDA in a bad state");
        ++fails;
    }
    if (basalt::core::calibrate_decode_expert_rate(n, 1536, 1536) != 0.0 || cudaGetLastError() != cudaSuccess) {
        std::puts("FAIL invalid decode calibration device");
        ++fails;
    }
    for (int dev = 0; dev < n; ++dev) {
        const double rows = basalt::core::calibrate_rows_per_sec(dev, 1536, 1536);
        if (!(rows > 0.0) || !std::isfinite(rows) || rows != basalt::core::calibrate_rows_per_sec(dev, 1536, 1536) ||
            cudaGetDevice(&current) != cudaSuccess || current != original) {
            std::printf("FAIL device %d prefill calibration or device restore\n", dev);
            ++fails;
        }
        const double rate = basalt::core::calibrate_decode_expert_rate(dev, 1536, 1536);
        if (!(rate > 0.0) || !std::isfinite(rate) ||
            rate != basalt::core::calibrate_decode_expert_rate(dev, 1536, 1536) ||
            cudaGetDevice(&current) != cudaSuccess || current != original) {
            std::printf("FAIL device %d decode calibration or device restore\n", dev);
            ++fails;
        }
        cudaDeviceProp prop{};
        std::string name;
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) name = prop.name;
        for (const Shape& s : shapes) {
            std::string why;
            if (!basalt::core::calibrate_gemm_validate(dev, s.M, s.N, s.K, why)) {
                std::printf("FAIL device %d (%s) %s: %s\n", dev, name.c_str(), s.what, why.c_str());
                ++fails;
            }
        }
    }
    if (fails == 0) {
        std::printf("calibration_tile_test: OK (%d device(s), %zu shapes)\n", n, sizeof shapes / sizeof shapes[0]);
        return 0;
    }
    std::printf("calibration_tile_test: %d failure(s)\n", fails);
    return 1;
}
