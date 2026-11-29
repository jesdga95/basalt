// tests/kernels/red_control.cu - the red-control of the compute-sanitizer tail check.
//
// A sanitizer gate that cannot see an over-read is worse than no gate: a green run would be read as "no tail
// over-read" when nothing was checked. This test plants over-reads and says whether they were caught.
//
//   red_control                    the clean run: reads inside the allocations, exits 0
//   red_control --red-control      plants a one-byte over-read past a 17-byte allocation
//   red_control --band-control     plants a one-byte over-read past a 2 MiB allocation
//
// The two controls answer different questions, and both are needed.
//
// The 17-byte one asks whether the sanitizer is attached and running the device code at all: a read one byte past a
// small allocation faults even under plain memcheck, so a miss here means the sanitizer never ran.
//
// The 2 MiB one asks whether the guard band is live: the driver serves a 2 MiB allocation from a 2 MiB slab, so
// without `--padding 65536` the byte past its end belongs to another allocation and the read is legal. This is the
// blind spot plain memcheck has, and it is the one a green parity run must not be trusted on. A miss here means the
// guard band is not in effect, however healthy the sanitizer looks.
//
// tools/run_sanitizer.sh runs both before the parity test and refuses to trust a run where either did not fault.
#include "redzone.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

namespace {

// The planted over-read: one byte past the allocation. 17 is not a power of two and not a multiple of any tile
// size, so the byte past the end sits inside the allocation's own page and only a byte-granular redzone catches it.
__global__ void red_control_planted(uint8_t* p, size_t n) {
    volatile uint8_t v = *(volatile uint8_t*)(p + n);
    if (v == 0xff) std::printf("unreachable\n");
}

// The clean run's read: the first byte, well inside the allocation.
__global__ void red_control_clean(uint8_t* p) {
    volatile uint8_t v = p[0];
    if (v == 0xff) std::printf("unreachable\n");
}

// Runs the kernel over an allocation of `bytes` and reports whether the read faulted. The allocation is poisoned
// first, so a read that is not issued at all cannot pass for a caught one.
bool plant_and_check(size_t bytes, bool clean) {
    uint8_t* p = redzone::exact_poisoned(bytes, 0x5a);
    if (clean) red_control_clean<<<1, 1>>>(p);
    else        red_control_planted<<<1, 1>>>(p, bytes);
    cudaError_t e = cudaDeviceSynchronize();
    cudaFree(p);
    return e != cudaSuccess;
}

}  // namespace

int main(int argc, char** argv) {
    bool plant = false, band = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--red-control") == 0) plant = true;
        else if (std::strcmp(argv[i], "--band-control") == 0) band = true;
        else {
            std::fprintf(stderr, "usage: red_control [--red-control] [--band-control]\n");
            return 2;
        }
    }

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("red control: no CUDA device, nothing to check\n");
        return 77;  // the same skip code the other GPU tests use
    }

    if (band) {
        // The guard band: only `--padding` makes the byte past a 2 MiB allocation an invalid access.
        if (plant_and_check(redzone::kGuardBandSize, false)) {
            std::printf("red control: the planted over-read past a %zu B allocation faulted: the guard band is live\n",
                        redzone::kGuardBandSize);
            return 3;
        }
        std::printf("red control: the planted over-read past a %zu B allocation did NOT fault: the guard band is NOT live\n",
                    redzone::kGuardBandSize);
        return 0;
    }

    if (plant) {
        // The sanitizer itself: a read one byte past a 17-byte allocation faults even under plain memcheck.
        if (plant_and_check(17, false)) {
            std::printf("red control: the planted over-read faulted: the sanitizer is running the device code\n");
            return 3;
        }
        std::printf("red control: the planted over-read did NOT fault: the sanitizer is NOT running the device code\n");
        return 0;
    }

    // The clean run: reads inside the allocations, which must be clean under the sanitizer.
    if (plant_and_check(17, true) || plant_and_check(redzone::kGuardBandSize, true)) {
        std::printf("red control: a read inside the allocation failed: the sanitizer is flagging valid reads\n");
        return 2;
    }
    std::printf("red control: clean run, no planted over-read\n");
    return 0;
}
