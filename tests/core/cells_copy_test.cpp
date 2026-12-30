// core::cells_copy: every byte of a run of cells lands at its own place on the card and comes back, for rows of any width, cells
// side by side with others or end to end, and a run cut inside a cell; the bytes between the cells stay as they were.
// Needs a CUDA device; skips (77) without one.
#include "basalt/core/pooled_kv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
constexpr size_t kCells = 1001;
constexpr uint8_t kBetween = 0xEE;

// [0, n) in runs that start and end inside a cell
template <class F>
bool in_runs(size_t n, size_t row, F&& copy) {
    const size_t cuts[] = {0, row / 3, 5 * row + 7, 400 * row, 700 * row - 1, n};
    for (size_t i = 0; i + 1 < std::size(cuts); ++i)
        if (!copy(cuts[i], cuts[i + 1] - cuts[i])) return false;
    return true;
}

bool round_trip(size_t row, int64_t stride) {
    const size_t pitch = stride == 0 ? row : (size_t) stride, n = row * kCells;
    std::vector<uint8_t> image(n), want(pitch * kCells, kBetween), got(want.size()), back(n);
    for (size_t i = 0; i < n; ++i) {
        image[i] = (uint8_t) (i * 131u + i / 251u);
        want[i / row * pitch + i % row] = image[i];
    }
    void* p = nullptr;
    if (cudaMalloc(&p, want.size()) != cudaSuccess) return false;
    uint8_t* const dev = static_cast<uint8_t*>(p);
    const bool ok =
        cudaMemset(dev, kBetween, want.size()) == cudaSuccess &&
        in_runs(n, row, [&](size_t at, size_t k) { return basalt::core::cells_copy(image.data() + at, dev, at, k, row, stride, false); }) &&
        cudaMemcpy(got.data(), dev, got.size(), cudaMemcpyDeviceToHost) == cudaSuccess && got == want &&
        in_runs(n, row, [&](size_t at, size_t k) { return basalt::core::cells_copy(back.data() + at, dev, at, k, row, stride, true); }) &&
        back == image;
    return cudaFree(p) == cudaSuccess && ok;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        (void) cudaGetLastError();
        std::puts("no CUDA device: skipped");
        return 77;
    }
    int fails = 0;
    for (const size_t row : {48, 128, 144, 240, 256, 272, 512, 1000})
        for (const int64_t stride : {(int64_t) 0, (int64_t) row, (int64_t) row + 16, (int64_t) row * 26})
            if (!round_trip(row, stride)) {
                std::printf("FAIL %zu-byte rows, %lld bytes apart\n", row, (long long) stride);
                ++fails;
            }
    std::printf("cells_copy: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
